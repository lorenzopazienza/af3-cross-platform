import pathlib
import sys

import pytest

REPO = pathlib.Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO / 'analysis'))
sys.path.insert(0, str(REPO / 'harness'))

# Tests that rebuild plans, budgets, or session lists from the run records of the study. Git does not hold these
# records (results/ is in Zenodo records R1 and R2), so a clone without them skips the tests.
NEED_RESULTS = {
    'test_aut.py': ('test_plans_are_up_to_date_and_match_the_specification',),
    'test_config_diff_fu29_33.py': ('test_the_source_sessions',),
    'test_dtp.py': ('test_plans_are_up_to_date_and_match_the_specification',),
    'test_feat_plans.py': ('test_parts_file_has_one_cpu_part_per_host_family',),
    'test_fu10.py': ('test_generator_output_is_up_to_date', 'test_config_diff_shows_only_the_intended_differences'),
    'test_fu11_12.py': ('test_generator_output_is_up_to_date', 'test_config_diff_shows_only_the_intended_differences'),
    'test_fu13.py': ('test_plans_are_up_to_date_and_match_the_specification', 'test_earlier_plans_are_unchanged'),
    'test_fu14.py': ('test_plans_are_up_to_date_and_match_the_specification', 'test_earlier_plans_are_unchanged'),
    'test_fu22_27_plans.py': ('test_generated_files_are_up_to_date',),
    'test_fu29_33_budget.py': ('test_the_cap_of_follow_up_31_is_recomputed_from_its_plans',),
    'test_fu29_33_plans.py': ('test_generated_files_are_up_to_date', 'test_mlf_files_are_up_to_date'),
    'test_fu7_10.py': ('test_generator_output_is_up_to_date', 'test_config_diff_shows_only_the_factor_under_study'),
    'test_hlo.py': ('test_plans_are_up_to_date_and_as_specified',),
    'test_msa_plans.py': ('test_generator_output_is_up_to_date',),
    'test_rcf.py': ('test_plans_are_up_to_date_and_match_the_specification',),
    'test_rcx.py': ('test_plans_are_up_to_date_and_match_the_specification', 'test_earlier_plans_are_unchanged'),
    'test_tri.py': ('test_plans_are_up_to_date_and_match_the_specification',),
    'test_xvm.py': ('test_plans_are_up_to_date_and_match_the_specification',),
}


def pytest_collection_modifyitems(items):
  if (REPO / 'results' / 'analysis' / 'main_20261014' / 'sessions_main.txt').is_file():
    return
  for item in items:
    if getattr(item, 'originalname', item.name) in NEED_RESULTS.get(item.path.name, ()):
      item.add_marker(pytest.mark.skip(reason='results/ is absent (Zenodo records R1 and R2)'))
