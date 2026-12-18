"""Train and use the selected Gaussian Mixture Model for booking groups."""
import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split

from clustering.evaluation import profile_names
from clustering.features import GMM_COLUMNS, gmm_inputs, read_booking_row
from clustering.models import (
    explain_tree_row, fit_component_model, fit_surrogate_tree, surrogate_fidelity, surrogate_inputs,
)
from clustering.preprocessing import (
    GMM_DATA_PATH, booking_segment_feature_weights, load_gmm_selected_evaluation_profiles,
    prepare_booking_segment_inputs,
)
from clustering.tuning import TUNED_GMM_CONFIG, TUNED_GMM_PREPROCESSING


def fit_tuned_booking_model(bookings, evaluation, country, *, return_state=False):
    """Fit the tuned GMM once and return the matrices used for assignment."""
    options = dict(TUNED_GMM_PREPROCESSING)
    numeric_weights = options.pop("numeric_weights")
    country_weight = options.pop("country_weight")
    (training, test), preprocessing, *states = prepare_booking_segment_inputs(
        bookings, evaluation, country, return_state=return_state, **options,
    )
    weights = booking_segment_feature_weights(training.shape[1], numeric_weights, country_weight)
    training = training * weights
    settings = dict(TUNED_GMM_CONFIG)
    components = settings.pop("n_components")
    model, seconds = fit_component_model(training, components, **settings)
    result = (model, seconds, training, test * weights, preprocessing)
    return (*result, {**states[0], "weights": weights}) if return_state else result


def fit_tuned_gmm(data_path=GMM_DATA_PATH, booking=None, *, include_all_arrivals=False, entries=None):
    """Fit the selected model and its explanation tree on pre-2017 arrivals."""
    splits = load_gmm_selected_evaluation_profiles(
        data_path, extra_categories=("ReservedRoomType", "Meal"),
    )
    bookings = pd.concat(splits, ignore_index=True) if include_all_arrivals else splits[0]
    country = pd.read_csv(data_path, usecols=['Country']).Country.astype('string').str.strip()
    if booking is None and entries is None:
        evaluation = bookings.iloc[:1]
    else:
        evaluation = pd.DataFrame([booking]) if entries is None else entries.reset_index(drop=True).copy()
        evaluation['_source_index'] = np.arange(len(country), len(country) + len(evaluation))
        country = pd.concat((country, evaluation.set_index('_source_index').Country), axis=0)
    gmm, seconds, training, evaluation_matrix, preprocessing, state = fit_tuned_booking_model(
        bookings, evaluation, country, return_state=True,
    )
    probabilities = gmm.predict_proba(training)
    labels = probabilities.argmax(axis=1)
    bookings['cluster'] = labels
    bookings['Country'] = country.loc[bookings['_source_index']].fillna('Unknown').to_numpy()
    medians = bookings.groupby('cluster')[['LeadTime','TotalNights','TotalGuests']].median().reset_index()
    names = profile_names(medians)
    if len(set(names.values())) != len(names):
        names = {cluster: f'{name} (group {cluster})' for cluster,name in names.items()}
    bookings['profile'] = bookings.cluster.map(names)
    sorted_probs = np.sort(probabilities, axis=1)
    bookings['membership_gap'] = sorted_probs[:, -1]-sorted_probs[:, -2]
    bookings['borderline'] = bookings.membership_gap.le(0.20)
    bookings['log_likelihood'] = gmm.score_samples(training)
    training_indices, holdout_indices = train_test_split(
        np.arange(len(bookings)), test_size=.2, random_state=42, stratify=labels,
    )
    grading_tree, grading_encoder = fit_surrogate_tree(bookings.iloc[training_indices],labels[training_indices])
    agreement, macro_f1 = surrogate_fidelity(
        bookings.iloc[holdout_indices],labels[holdout_indices],grading_tree,grading_encoder,
    )
    tree, encoder = fit_surrogate_tree(bookings, labels)
    metrics = dict(
        training_bookings=len(bookings), model_converged=gmm.converged_, fit_seconds=seconds,
        **TUNED_GMM_CONFIG, **TUNED_GMM_PREPROCESSING, **preprocessing,
        tree_holdout_bookings=len(holdout_indices), tree_holdout_agreement=agreement,
        tree_holdout_macro_f1=macro_f1, tree_final_training_bookings=len(bookings),
    )
    result = {'bookings':bookings, 'metrics':metrics, 'tree':tree, 'names':names,
              'weighted_features':training, 'memberships':probabilities,
              'artifact': {'estimator': gmm, 'preprocessing': state, 'names': names,
                           'explanation_tree': tree, 'tree_country_encoder': encoder}}
    if booking is None and entries is None:
        return result

    memberships = gmm.predict_proba(evaluation_matrix)
    ranked = np.argsort(-memberships, axis=1, kind="stable")[:, :2]
    top = np.take_along_axis(memberships, ranked, axis=1)
    assigned = [names[label] for label in ranked[:, 0]]
    runners_up = [names[label] for label in ranked[:, 1]]
    borderline = top[:, 0] - top[:, 1] <= .20
    if entries is not None:
        tree_labels = tree.predict(surrogate_inputs(evaluation, encoder))
        result["prediction_rows"] = entries.reset_index(drop=True).assign(
            cluster=ranked[:, 0], group=assigned, membership=top[:, 0],
            runner_up=runners_up, runner_up_membership=top[:, 1],
            borderline=borderline, tree_cluster=tree_labels,
            tree_group=[names[label] for label in tree_labels],
            tree_matches=ranked[:, 0] == tree_labels,
        )
    if booking is not None:
        result['prediction'] = {
            'group': assigned[0], 'runner_up': runners_up[0],
            'membership': top[0, 0], 'runner_up_membership': top[0, 1],
            'borderline': bool(borderline[0]),
            **explain_tree_row(evaluation,tree,encoder),
        }
    return result


def parse_booking(row):
    """Parse lead time, nights, guests and country."""
    lead, nights, guests, country = read_booking_row(row, GMM_COLUMNS)
    try:
        lead, nights, guests = int(lead), int(nights), int(guests)
    except ValueError as error:
        raise ValueError('Use whole numbers for days, nights, and guests.') from error
    if lead < 0 or nights < 0 or guests < 1:
        raise ValueError('Days and nights must be nonnegative, and guests must be at least one.')
    if len(country) != 3 or not country.isascii() or not country.isalpha():
        raise ValueError('Enter a three-letter country code, such as DEU, GBR, or PRT.')
    return dict(LeadTime=lead, TotalNights=nights, TotalGuests=guests, Country=country.upper())


def explain_booking_prediction(booking, data_path=GMM_DATA_PATH):
    """Assign the booking with the tuned GMM and its tree fitted on pre-2017 arrivals."""
    fitted = fit_tuned_gmm(data_path, booking=booking)
    details = fitted['prediction']
    tree_group = fitted['names'][details['cluster']]
    return {
        "training_bookings": fitted["metrics"]["training_bookings"],
        "group": details["group"],
        "tree_group": tree_group,
        "tree_matches": tree_group == details["group"],
        "tree_conditions": details["conditions"],
        "tree_leaf_purity": details["leaf_purity"],
        "tree_leaf_samples": details["leaf_samples"],
        "tree_holdout_agreement": fitted["metrics"]["tree_holdout_agreement"],
        "membership": details["membership"],
        "runner_up": details["runner_up"],
        "runner_up_membership": details["runner_up_membership"],
        "borderline": details["borderline"],
    }


def predict_booking_csv(rows, data_path=GMM_DATA_PATH):
    """Fit the tuned model once and assign all supplied booking rows."""
    return fit_tuned_gmm(data_path, entries=gmm_inputs(rows))["prediction_rows"]
