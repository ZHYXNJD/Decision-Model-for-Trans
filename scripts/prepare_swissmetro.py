"""Prepare EPFL Swissmetro stated-choice data for Jev travel-choice experiments.

Usage (from the repository root):
    python scripts/prepare_swissmetro.py \
        --input data/raw/swissmetro.dat \
        --output data/processed/swissmetro_output

Outputs:
  swissmetro_cleaned.csv             All CHOICE 1/2/3 rows, split by respondent ID.
  swissmetro_pilot_ga0.csv           Pilot subset without GA pass holders.
  jev_pilot_test_inputs.jsonl        Model-facing scenarios only (NO observed CHOICE).
  jev_pilot_test_labels.csv          Kept separate from inputs to avoid target leakage.
  swissmetro_summary.json           Data and split summary.

NOTE: JSONL is model-agnostic structured scenario data, NOT the official Jev API payload.
      You must adapt it to the current choice API schema before submitting queries.
"""

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

CHOICE_MAP = {1: 'TRAIN', 2: 'SWISSMETRO', 3: 'CAR'}
PURPOSE_MAP = {
    1: 'commuting', 2: 'shopping', 3: 'business', 4: 'leisure',
    5: 'returning from work', 6: 'returning from shopping',
    7: 'returning from business', 8: 'returning from leisure', 9: 'other',
}
AGE_MAP = {1: '24 or younger', 2: '25–39', 3: '40–54',
           4: '55–65', 5: 'older than 65', 6: 'unknown'}
INCOME_MAP = {0: 'under 50', 1: 'under 50', 2: '50–100',
              3: 'over 100', 4: 'unknown'}
WHO_MAP = {0: 'unknown', 1: 'self', 2: 'employer', 3: 'shared with employer'}
LUGGAGE_MAP = {0: 'none', 1: 'one piece', 3: 'several pieces'}


def respondent_split(df, seed=42):
    """Deterministic 60/20/20 split at the *respondent* level."""
    ids = np.sort(df['ID'].unique())
    rng = np.random.default_rng(seed)
    rng.shuffle(ids)
    n_train = round(0.60 * len(ids))
    n_val = round(0.20 * len(ids))
    tr = set(ids[:n_train]); va = set(ids[n_train:n_train+n_val])
    return df['ID'].map(lambda i: 'train' if i in tr else ('val' if i in va else 'test'))


def make_jev_input(row):
    """Model-facing input. Observed CHOICE is deliberately not included."""
    profile = {
        'trip_purpose': PURPOSE_MAP.get(int(row['PURPOSE']), 'other'),
        'age_group': AGE_MAP.get(int(row['AGE']), 'unknown'),
        'sex': 'male' if row['MALE'] == 1 else 'female',
        'annual_income_thousand_chf': INCOME_MAP.get(int(row['INCOME']), 'unknown'),
        'first_class_passenger': bool(row['FIRST']),
        'fare_paid_by': WHO_MAP.get(int(row['WHO']), 'unknown'),
        'luggage': LUGGAGE_MAP.get(int(row['LUGGAGE']), 'unknown'),
        'has_ga_annual_transport_pass': bool(row['GA']),
    }
    options = [
        {'name': 'TRAIN', 'travel_time_min': int(row['TRAIN_TT']),
         'trip_cost_chf': int(row['TRAIN_CO']),
         'service_headway_min': int(row['TRAIN_HE'])},
        {'name': 'SWISSMETRO', 'travel_time_min': int(row['SM_TT']),
         'trip_cost_chf': int(row['SM_CO']),
         'service_headway_min': int(row['SM_HE']),
         'airline_style_seats': bool(row['SM_SEATS'])},
    ]
    if row['CAR_AV'] == 1:
        options.append({'name': 'CAR', 'travel_time_min': int(row['CAR_TT']),
                        'trip_cost_chf': int(row['CAR_CO'])})
    return {
        'row_id': int(row['row_id']),
        'split': str(row['split']),
        'instruction': (
            'Predict the stated travel-mode choice of a Swiss survey participant '
            'in a hypothetical intercity travel scenario. '
            'Return a probability distribution over the available alternatives, '
            'not advice about the objectively best alternative.'
        ),
        'traveler': profile,
        'available_alternatives': options,
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--input', default='data/raw/swissmetro.dat')
    parser.add_argument('--output', default='data/processed/swissmetro_output')
    parser.add_argument('--seed', type=int, default=42)
    args = parser.parse_args()
    source = Path(args.input)
    out = Path(args.output)
    out.mkdir(parents=True, exist_ok=True)

    raw = pd.read_csv(source, sep='\t')
    raw.insert(0, 'row_id', np.arange(1, len(raw) + 1))
    expected = ['ID', 'CHOICE', 'PURPOSE', 'GA', 'TRAIN_AV', 'SM_AV', 'CAR_AV']
    assert all(c in raw.columns for c in expected), 'Missing required columns'
    assert not raw[expected].isna().any().any(), 'Unexpected NaN in core fields'
    assert raw['ID'].notna().all()

    df = raw.loc[raw['CHOICE'].isin([1, 2, 3])].copy()
    availability = {'TRAIN_AV': 1, 'SM_AV': 2, 'CAR_AV': 3}
    for col, choice_id in availability.items():
        assert not ((df['CHOICE'] == choice_id) & (df[col] == 0)).any(), \
            f'Observed choice is unavailable: {col}'
    df['choice_name'] = df['CHOICE'].map(CHOICE_MAP)
    df['split'] = respondent_split(df, seed=args.seed)

    # Raw GA fares may be *annual* ticket values, not a trip-level marginal fare.
    # These cost variants are recorded for future analysis, but we avoid GA
    # rows in the first Jev pilot because their price interpretation is unclear.
    df['train_cost_ga_adjusted_chf'] = np.where(df['GA'] == 1, 0, df['TRAIN_CO'])
    df['sm_cost_biogeme_assumption_chf'] = np.where(df['GA'] == 1, 0, df['SM_CO'])
    df['ga_fare_interpretation_warning'] = df['GA'].eq(1)

    df.to_csv(out / 'swissmetro_cleaned.csv', index=False)
    pilot = df.loc[df['GA'] == 0].copy()
    pilot.to_csv(out / 'swissmetro_pilot_ga0.csv', index=False)

    test = pilot.loc[pilot['split'] == 'test']
    with (out / 'jev_pilot_test_inputs.jsonl').open('w', encoding='utf-8') as fh:
        for _, row in test.iterrows():
            fh.write(json.dumps(make_jev_input(row), ensure_ascii=False) + '\n')
    test[['row_id', 'ID', 'CHOICE', 'choice_name']].to_csv(
        out / 'jev_pilot_test_labels.csv', index=False
    )
    summary = {
        'raw_rows': int(len(raw)),
        'raw_respondents': int(raw.ID.nunique()),
        'unknown_choice_rows_removed': int((raw.CHOICE == 0).sum()),
        'clean_rows': int(len(df)),
        'clean_respondents': int(df.ID.nunique()),
        'pilot_ga0_rows': int(len(pilot)),
        'pilot_ga0_respondents': int(pilot.ID.nunique()),
        'choice_counts_clean': {CHOICE_MAP[k]: int((df.CHOICE == k).sum()) for k in CHOICE_MAP},
        'split_all': {k: {'rows': int(len(z)), 'respondents': int(z.ID.nunique())}
                      for k, z in df.groupby('split')},
        'split_ga0': {k: {'rows': int(len(z)), 'respondents': int(z.ID.nunique())}
                       for k, z in pilot.groupby('split')},
        'test_scenarios_for_jev': int(len(test)),
        'notes': [
            'This is stated-preference survey data, not observed real-world mode choice.',
            'One respondent has 9 scenarios. Always split by respondent ID.',
            'CAR_AV=0 means CAR is unavailable, not a zero-time/zero-cost option.',
            'GA=1 fares may reflect annual-pass costs. GA=0 is the initial pilot.',
            'Official Biogeme GA fare adjustment sets both TRAIN and SM costs to 0; '
            'this is a modeling assumption, not automatically the observed marginal fares.',
        ],
    }
    (out / 'swissmetro_summary.json').write_text(
        json.dumps(summary, ensure_ascii=False, indent=2), encoding='utf-8'
    )
    print(json.dumps(summary, indent=2, ensure_ascii=False))

if __name__ == '__main__':
    main()
