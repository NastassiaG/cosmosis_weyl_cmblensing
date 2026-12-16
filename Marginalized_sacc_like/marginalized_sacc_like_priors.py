"""
Analytically marginalised SACC likelihood with Gaussian nuisance priors
=======================================================================

Modified version of the CosmoSiS standard library SACC likelihood
(cosmosis-standard-library: likelihood/sacc/sacc_like.py; compared against
main, commit a51c641). Original code: Copyright (c) The CosmoSIS Team,
BSD 2-Clause licence (see licenses/COSMOSIS_LICENSE).

This version: Gaussian priors on the nuisance amplitudes, read from a
separate file. N amplitudes must have a prior; A amplitudes without a
prior are given a flat (improper) prior.
See marginalized_sacc_like.py for the flat-prior version.

This model is used in the analysis in Grimm, Harscouet and Alonso (2026). 
Modelling is described therein. 

Differences from the original sacc_like.py
------------------------------------------
Data loading, scale cuts and covariance handling (build_data,
build_covariance, extract_theory_points) are unchanged. Added:

  * build_template_row_mapping, extract_N_template, extract_A_template,
    extract_template_matrix: build the template matrix T in SACC
    data-vector order. The galaxy bins are inferred from the SACC file
    (lens tracers must be named ``lens_<i>``; parameter names use i+1,
    e.g. lens_0 -> Agg1), so no number of bins is hard-coded. Columns are
    only created for (data type, bin) pairs that are present after cuts.
    Only cl_gg (auto-bin) and cl_gk data types are supported.
  * do_likelihood is replaced by the analytically marginalised version.

New ini options:
  marginalize_A  (bool, default T)  include the A templates; if F only
                 the N templates are marginalised over.
  nuisance_prior_file  (string, required)  INI file (any section
                 names) with entries ``<name> = gaussian <mean> <sigma>``,
                 e.g. ``Ngg1 = gaussian 0.0 1e-8``.

New outputs in the data_vector section:
  2pt_CHI2 (marginalised chi2), 2pt_LOGDET_F, 2pt_A_BEST (best-fit
  nuisance amplitudes), 2pt_LOG_DET, 2pt_NORM,
  2pt_theory_marginal_best, nuisance_best_<name> for each amplitude

Caveats: because do_likelihood is overridden, the original options
``sellentin``, ``save_theory`` and ``save_realization`` have no effect
(the Anderson-Hartlap correction via ``covariance_realizations`` is still
applied). ``2pt_simulation`` is drawn around the best-fit
nuisance-corrected theory.
"""

import sacc
from cosmosis.gaussian_likelihood import GaussianLikelihood
from cosmosis.datablock import names
from scipy.linalg import cho_factor, cho_solve
import numpy as np
import re
import sacc_likelihoods
import configparser

default_sections = {
    # Spectrum default sections
    "cl_ee": ("spectrum", "shear_cl",),
    "galaxy_shear_cl_ee": ("spectrum", "shear_cl",),
    "cl_bb": ("spectrum", "shear_cl_bb",),
    "galaxy_shear_cl_bb": ("spectrum", "shear_cl_bb",),
    "cl_eb": ("spectrum", "shear_cl_eb",),
    "galaxy_shear_cl_eb": ("spectrum", "shear_cl_eb",),
    "cl_be": ("spectrum", "shear_cl_be",),
    "galaxy_shear_cl_be": ("spectrum", "shear_cl_be",),
    "galaxy_density_cl": ("spectrum", "galaxy_cl",),
    "galaxy_shearDensity_cl_e": ("spectrum", "galaxy_shear_cl",),
    "galaxy_shearDensity_cl_b": ("spectrum", "galaxy_shear_cl",),

    # Real default sections
    "xi_ee": ("real", "shear_xi",),
    "galaxy_shear_xi_ee": ("real", "shear_xi",),
    "xi_bb": ("real", "shear_xi_bb",),
    "galaxy_shear_xi_bb": ("real", "shear_xi_bb",),
    "xi_eb": ("real", "shear_xi_eb",),
    "galaxy_shear_xi_eb": ("real", "shear_xi_eb",),
    "xi_be": ("real", "shear_xi_be",),
    "galaxy_shear_xi_be": ("real", "shear_xi_be",),
    "galaxy_shear_xi_minus": ("real", "shear_xi_minus",),
    "galaxy_shear_xi_plus": ("real", "shear_xi_plus",),
    "galaxy_shear_xi_imagMinus": ("real", "shear_xi_minus",),
    "galaxy_shear_xi_imagPlus": ("real", "shear_xi_plus",),
    "galaxy_density_xi": ("real", "galaxy_xi",),
    "galaxy_shearDensity_xi_t": ("real", "galaxy_shear_xi",),
    "galaxy_shearDensity_xi_x": ("real", "galaxy_shear_xi",),

    # COSEBI's and Psi-stats default sections
    "galaxy_shear_cosebi_bb": ("cosebis", "cosebis_b"),
    "galaxy_shear_cosebi_ee": ("cosebis", "cosebis"),
    "galaxy_shearDensity_cosebi_e": ("cosebis", "psi_stats_gm"),
    "galaxy_density_cosebi": ("cosebis", "psi_stats_gg"),

    # One-point default sections
    # Come back and think about the naming here later:
    "galaxy_stellarmassfunction": ("one_point_mass", "smf",),
    "galaxy_luminosityfunction": ("one_point_luminosity", "lf",),
}


def load_nuisance_priors(filename):
    config = configparser.ConfigParser()
    config.optionxform = str

    with open(filename, "r") as f:
        config.read_file(f)

    priors = {}

    for section in config.sections():
        for name, specification in config.items(section):
            parts = specification.split()

            if len(parts) != 3 or parts[0].lower() != "gaussian":
                raise ValueError(
                    f"Invalid prior: {section}/{name}"
                )

            mean = float(parts[1])
            sigma = float(parts[2])

            if not np.isfinite(mean):
                raise ValueError(f"Invalid prior mean: {name}")

            if not np.isfinite(sigma) or sigma <= 0:
                raise ValueError(f"Invalid prior sigma: {name}")

            if name in priors:
                raise ValueError(f"Duplicate prior: {name}")

            priors[name] = (mean, sigma)

    return priors


class SaccClLikelihood(GaussianLikelihood):
    # This is a sub-class of the class GaussianLikelihood
    # which can be found in the file ${COSMOSIS_SRC_DIR}/cosmosis/gaussian_likelihood.py
    # That super-class implements the generic behaviour that all Gaussian likelihoods
    # follow - the basic form of the likelihoods, inverting covariance matrices, saving
    # results, etc.  This sub-clas does the parts that are specific to this 2-pt
    # likelihood - loading data from a file, getting the specific theory prediction
    # to which to compare it, etc.
    like_name = "2pt"

    def __init__(self, options):
        self.save_theory = options.get_string("save_theory", "")
        self.save_realization = options.get_string("save_realization", "")
        self.flip = options.get_string("flip", "").split()
        self.sacc_like = options.get_string("sacc_like", "twopoint")
        self.marginalize_A = options.get_bool("marginalize_A", True)
        prior_file = options.get_string("nuisance_prior_file")

        self.nuisance_priors = load_nuisance_priors(prior_file)

        super().__init__(options)

        self.template_row_info = (self.build_template_row_mapping())

        # Compute the N template once during initialization.
        # SACC data, scale cuts and windows are now available.
        self.N_template_vector = self.extract_N_template(None)


    def build_template_row_mapping(self):
        """
        Map each retained SACC data point to
        (data_type, zero-based galaxy bin).

        Uses the same data-type concatenation order
        as extract_theory_points().
        """
        row_info = []

        for data_type in self.sacc_data.get_data_types():
            indices = self.sacc_data.indices(data_type)

            for index in indices:
                point = self.sacc_data.data[int(index)]

                if data_type == "cl_gg":
                    t1, t2 = point.tracers

                    if t1 != t2:
                        raise ValueError(
                            "Unexpected cross-bin clustering spectrum"
                        )

                    galaxy_bin = int(t1.split("_")[-1])

                elif data_type == "cl_gk":
                    t1, t2 = point.tracers

                    galaxy_tracers = [
                        t for t in (t1, t2)
                        if t.startswith("lens_")
                    ]

                    if len(galaxy_tracers) != 1:
                        raise ValueError(
                            f"Unexpected tracers: {point.tracers}"
                        )

                    galaxy_bin = int(
                        galaxy_tracers[0].split("_")[-1]
                    )

                else:
                    raise ValueError(
                        f"Unexpected data type: {data_type}"
                    )

                if galaxy_bin < 0:
                    raise ValueError(f"Negative galaxy bin index in {point.tracers}")

                row_info.append((data_type, galaxy_bin))

        if len(row_info) != len(self.data_y):
            raise ValueError("SACC row mapping size mismatch")

        # Galaxy bins that survive data_sets / keep_tracers / scale cuts,
        # determined from the SACC file rather than hard-coded.
        self.galaxy_bins = sorted({b for _, b in row_info})

        return row_info

    
    def extract_N_template(self, block):
        """
        Extract response to a constant-one spectrum,
        using the actual SACC windows.
        """
        values = []

        for data_type in self.sacc_data.get_data_types():
            for tracers in self.sacc_data.get_tracer_combinations(
                data_type
            ):
                for point in self.sacc_data.get_data_points(
                    data_type, tracers
                ):
                    window = point.get_tag("window")

                    if window is None:
                        response = 1.0
                    else:
                        index = point["window_ind"]
                        response = np.sum(
                            window.weight[:, index]
                        )

                    values.append(response)

        return np.asarray(values)


    def extract_A_template(self, block):
        """
        Return the k^2 P(k) template in exactly the
        same ordering as the baseline SACC theory.
        """
        template_sections = {
            "cl_gg": "galaxy_cl_2",
            "cl_gk": "galaxy_cmbkappa_cl_2",
        }

        template_vectors = []

        for data_type in self.sacc_data.get_data_types():

            category, _ = self.sections_for_names[data_type]
            section = template_sections[data_type]

            extract_prediction = getattr(
                sacc_likelihoods, self.sacc_like
            )

            vector, _ = extract_prediction(
                self.sacc_data,
                block,
                data_type,
                section,
                category=category,
                flip=self.flip,
                options=self.options,
            )

            template_vectors.append(np.asarray(vector))

        return np.concatenate(template_vectors)

    
    def extract_template_matrix(self, block):

        include_A = self.marginalize_A
        #N_vector = self.extract_N_template(block)
        N_vector = self.N_template_vector
        row_info = self.template_row_info

        n_data = len(row_info)

        # Only create a column for a (data type, bin) pair that has data:
        # an empty column with a flat prior would make F singular.
        present = set(row_info)
        gg_bins = [i for i in self.galaxy_bins if ("cl_gg", i) in present]
        gk_bins = [i for i in self.galaxy_bins if ("cl_gk", i) in present]

        names = []

        if include_A:
            names += [f"Agg{i+1}" for i in gg_bins]

        names += [f"Ngg{i+1}" for i in gg_bins]

        if include_A:
            names += [f"AgCMB{i+1}" for i in gk_bins]

        names += [f"NgCMB{i+1}" for i in gk_bins]

        T = np.zeros((n_data, len(names)))
        columns = {name: j for j, name in enumerate(names)}

        if include_A:
            A_vector = self.extract_A_template(block)
            if A_vector.shape != (n_data,):
                raise ValueError("A template length mismatch")

        for row, (data_type, i) in enumerate(row_info):

            bin_number = i + 1

            if data_type == "cl_gg":

                T[row, columns[f"Ngg{bin_number}"]] = N_vector[row]

                if include_A:
                    T[row, columns[f"Agg{bin_number}"]] = (
                        A_vector[row]
                    )

            elif data_type == "cl_gk":

                T[row, columns[f"NgCMB{bin_number}"]] = N_vector[row]

                if include_A:
                    T[row, columns[f"AgCMB{bin_number}"]] = (
                        A_vector[row]
                    )

        return T, names




    def build_data(self):
        filename = self.options.get_string('data_file')

        s = sacc.Sacc.load_fits(filename)
        self.sacc_data = s

        # All the names of two-points measurements that were found in the data
        # file
        all_names = s.get_data_types()

        # We may not want to use all the likelihoods in the file.
        # We can set an option to only use some of them
        data_sets = self.options.get_string("data_sets", default="all").split()
        if data_sets != ["all"]:
            for d in all_names:
                if d not in data_sets:
                    s.remove_selection(d)

        # Allow user to list a series of regular expression patterns, presumably
        # simple ones like source* lens* to be kept in the file
        tracer_patterns = self.options.get_string("keep_tracers", default=".*").split()
        tracer_re = [re.compile(pattern) for pattern in tracer_patterns]
        tracer_pairs = s.get_tracer_combinations()
        for tracers in tracer_pairs:
            matches = [any([p.match(t) for p in tracer_re]) for t in tracers]
            miss = ""
            for t, m in zip(tracers, matches):
                if not m:
                    miss = t

            if miss:
                print(f"Removing tracer combination {tracers} because {miss} does not match any pattern in {tracer_patterns}")
                s.remove_selection(tracers=(t1,t2))

        # The ones we actually used.
        self.used_names = s.get_data_types()

        # Check for scale cuts. In general, this is a minimum and maximum angle for
        # each spectrum, for each redshift bin combination. Which is clearly a massive pain...
        # but what can you do?

        valid_tags = ["ell", "theta", "n", "mass", "luminosity"]
        # We only support these tags for now, but we could add more
        for name in self.used_names:
            for tracers in s.get_tracer_combinations(name):
                if len(tracers) == 2:
                    t1, t2 = tracers
                    option_name = f"angle_range_{name}_{t1}_{t2}"
                else:
                    t1 = tracers[0]
                    option_name = f"onepoint_range_{name}_{t1}"
                    # also allow the invalid "angle_range" form
                    invalid_name = f"angle_range_{name}_{t1}"

                if self.options.has_value(option_name) or (len(tracers) == 1 and self.options.has_value(invalid_name)):
                    # if invalid_name is used, warn and substitute
                    if len(tracers) == 1 and self.options.has_value(invalid_name):
                        print(f"**** WARNING: '{invalid_name}' is not a valid option name. "
                              f"Use '{option_name}' instead.")
                        option_name = invalid_name
                    r = self.options.get_double_array_1d(option_name)
                    tags = np.unique([k for row in s.get_data_points(name) for k in row.tags])
                    for tag in valid_tags:
                        if tag in tags:
                            # Determine the tracer tuple based on the tag and data type
                            tracer_tuple = (t1, t2) if tag in ["ell", "theta", "n"] else (t1,)
                            # Create keyword arguments for lt and gt
                            kwargs_lt = {f"{tag}__lt": r[0]}
                            kwargs_gt = {f"{tag}__gt": r[1]}
                            # Call the remove_selection method
                            s.remove_selection(name, tracer_tuple, **kwargs_lt)
                            s.remove_selection(name, tracer_tuple, **kwargs_gt)

        for name in self.used_names:
            option_name = f"cut_{name}"
            if self.options.has_value(option_name):
                cuts = self.options[option_name].split()
                for cut in cuts:
                    tracers = cut.split(",")
                    s.remove_selection(name, tracers)

        # Info on which likelihoods we do and do not use
        print("Found these data sets in the file:")
        total_data_points = 0
        final_names = s.get_data_types()
        for name in all_names:
            if name in final_names:
                data_points = len(s.indices(name))
            else:
                data_points = 0
            if name in self.used_names:
                print(f"    - {name}  {data_points} data points after cuts   [using in likelihood]")
                total_data_points += data_points
            else:
                print(f"    - {name}  {data_points} data points after cuts   [not using in likelihood]")
        print(f"Total data points used = {total_data_points}")

        self.sections_for_names = {}
        for name in final_names:
            if self.options.has_value(f"{name}_section"):
                section = self.options[f"{name}_section"]
            elif name in default_sections:
                section = default_sections[name][1]
            else:
                raise ValueError(f"You need to specify {name}_section in the ini file as the data type {name} is not known.")
            print(f"Will look for theory prediction for data set {name} in section {section}")
            if self.options.has_value(f"{name}_category"):
                category = self.options[f"{name}_category"]
            elif name in default_sections:
                category = default_sections[name][0]
            else:
                raise ValueError(f"You need to specify {name}_category in the ini file as the data type {name} is not known.")
            self.sections_for_names[name] = (category, section)


        # build up the data vector from all the separate vectors.
        # Just concatenation
        data_vector = s.get_mean()

        # Make sure
        if len(data_vector) == 0:
            raise ValueError(
                f"No data was chosen to be used from 2-point data file {filename}. It was either not selectedin data_sets or cut out")

        # The x data is not especially useful here, so return None.
        # We will access the self.sacc_data directly later to
        # determine ell/theta values
        return None, data_vector

    def build_covariance(self):
        
        C = self.sacc_data.covariance.dense
        r = self.options.get_int('covariance_realizations', default=-1)
        self.sellentin = self.options.get_bool('sellentin', default=False)

        if self.sellentin:
            if not self.constant_covariance:
                print()
                print("You asked for the Sellentin-Heavens correction to be applied")
                print("But also asked for a non-constant (maybe Gaussian?) covariance")
                print("matrix.  I think that probably suggests you have made a mistake")
                print("somewhere unless you have thought about this quite carefully.")
                print()
            if r < 0:
                print()
                print("ERROR: You asked for the Sellentin-Heavens corrections")
                print("by setting sellentin=T, but you did not set covariance_realizations")
                print("If you want covariance_realizations=infinity you can use 0")
                print("(unlikely, but it's also possible you were super-perverse and set it negative?)")
                print()
                raise ValueError(
                    "Please set covariance_realizations for 2pt like. See message above.")
            elif r == 0:
                print()
                print("NOTE: You asked for the Sellentin-Heavens corrections")
                print("but set covariance_realizations=0. I am assuming you want")
                print("the limit of an infinite number of realizations, so we will just go back")
                print("to the original Gaussian model")
                print()
                self.sellentin = False
            else:
                # use proper correction
                self.covariance_realizations = r
                print()
                print("You set sellentin=T so I will apply the Sellentin-Heavens correction")
                print("for a covariance matrix estimated from Monte-Carlo simulations")
                print(f"(you told us it was {r} simulations in the ini file)")
                print("This analytic marginalization converts the Gaussian distribution")
                print("to a multivariate student's t distribution instead.")
                print()

        elif r > 0:
            # Just regular increase in covariance size, no Sellentin change.
            p = C.shape[0]
            # This x is the inverse of the alpha used in the old code
            # because that applied to the weight matrix not the covariance
            x = (r - 1.0) / (r - p - 2.0)
            C = C * x
            print()
            print(f"You set covariance_realizations={r} in the 2pt likelihood parameter file")
            print("So I will apply the Anderson-Hartlap correction to the covariance matrix")
            print(f"The covariance matrix is nxn = {p}x{p}")
            print(f"So the correction scales the covariance matrix by (r - 1) / (r - n - 2) = {x}")
            print()
        return C

    def extract_theory_points(self, block):
        theory = []
        dataset_names = []

        # We have a collection of data vectors, one for each spectrum
        # that we include. We concatenate them all into one long vector,
        # so we do the same for our theory data so that they match


        # Now we actually loop through our data sets
        for data_type in self.sacc_data.get_data_types():
            category, section = self.sections_for_names[data_type]
            if "one_point" in category:
                extract_prediction = sacc_likelihoods.onepoint
                extract_kwargs = {}
            else:
                extract_prediction = getattr(sacc_likelihoods, self.sacc_like, None)
                if extract_prediction is None:
                    raise ValueError(f"2pt likelihood requires the {self.sacc_like} method to be defined")
                extract_kwargs = {"flip": self.flip, "options": self.options}

            theory_vector, metadata_vectors = extract_prediction(
                self.sacc_data, block, data_type, section, category=category, **extract_kwargs
            )

            # We also save metadata vectors such as the bin indices
            # and angles, so that we can use them in plotting etc.
            for name, vector in metadata_vectors.items():
                block[names.data_vector, f"{data_type}_{name}"] = vector

            theory.append(theory_vector)
            dataset_names.append(np.repeat(data_type, len(theory_vector)))


        dataset_names = np.concatenate(dataset_names)
        block[names.data_vector, self.like_name+"_name"] = dataset_names

        # the thing it does want is the theory vector, for comparison with
        # the data vector
        theory = np.concatenate(theory)
        return theory

    def do_likelihood(self, block):

        x = np.atleast_1d(self.extract_theory_points(block))
        mu = np.atleast_1d(self.data_y)

        if not self.constant_covariance:
            self.cov = np.atleast_2d(
                self.extract_covariance(block)
            )
            self.inv_cov = np.atleast_2d(
                self.extract_inverse_covariance(block)
            )

        T, parameter_names = self.extract_template_matrix(block)

        if T.shape[0] != mu.size:
            raise ValueError("Template matrix row mismatch")


        n_par = len(parameter_names)

        prior_mean = np.zeros(n_par)
        prior_precision = np.zeros(n_par)
        logdet_prior_gaussian = 0.0

        for j, name in enumerate(parameter_names):

            if name in self.nuisance_priors:
                # Gaussian prior specified in the INI file
                mean, sigma = self.nuisance_priors[name]

                prior_mean[j] = mean
                prior_precision[j] = 1.0 / sigma**2

                logdet_prior_gaussian += 2.0 * np.log(sigma)

            elif name.startswith("A"):
                # No prior specified: flat over the real line
                continue

            elif name.startswith("N"):
                # Require explicit Gaussian priors for N
                raise ValueError(
                    f"Missing Gaussian prior for {name}"
                )

            else:
                raise ValueError(
                    f"Unknown nuisance parameter: {name}"
                )


        # CosmoSIS convention: theory minus data
        d = x + T @ prior_mean - mu

        Wd = self.inv_cov @ d
        WT = self.inv_cov @ T

        F = T.T @ WT
        F[np.diag_indices_from(F)] += prior_precision

        q = T.T @ Wd

        factor = cho_factor(
            F, lower=True, check_finite=False
        )
        z = cho_solve(
            factor, q, check_finite=False
        )

        chi2_marg = float(d @ Wd - q @ z)

        logdet_F = float(
            2.0 * np.log(np.diag(factor[0])).sum()
        )

        a_best = prior_mean - z

        for j, name in enumerate(parameter_names):
            block[
                names.data_vector,
                f"nuisance_best_{name}"
            ] = float(a_best[j])

        if not self.constant_covariance:
            log_det = self.extract_covariance_log_determinant(block)
        else:
            log_det = self.log_det_constant

        norm = -0.5 * log_det

        like = float(
            -0.5 * (
                chi2_marg + logdet_F + logdet_prior_gaussian
            ) + norm
        )

        block[names.likelihoods,
              self.like_name + "_LIKE"] = like

        block[names.data_vector,
              self.like_name + "_CHI2"] = chi2_marg

        block[names.data_vector,
              self.like_name + "_N"] = mu.size

        block[names.data_vector,
              self.like_name + "_LOGDET_F"] = logdet_F

        block[names.data_vector,
              self.like_name + "_A_BEST"] = a_best

        block[names.data_vector,
              self.like_name + "_LOG_DET"] = float(log_det)

        block[names.data_vector,
              self.like_name + "_NORM"] = float(norm)

        if self.likelihood_only:
            return

        block[names.data_vector,
              self.like_name + "_theory"] = x

        block[names.data_vector,
              self.like_name + "_data"] = mu

        block[names.data_vector,
              self.like_name + "_inverse_covariance"] = self.inv_cov

        if self.cov is not None:
            block[names.data_vector,
                  self.like_name + "_covariance"] = self.cov

            if not self.constant_covariance:
                self.chol = np.linalg.cholesky(self.cov)

            x_best = x + T @ a_best

            block[names.data_vector,
                  self.like_name + "_theory_marginal_best"] = x_best

            block[names.data_vector,
                  self.like_name + "_simulation"] = (
                      self.simulate_data_vector(x_best)
                  )



setup, execute, cleanup = SaccClLikelihood.build_module()
