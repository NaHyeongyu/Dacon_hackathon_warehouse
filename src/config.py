from src.paths import data_path


RANDOM_STATE = 42
N_SPLITS = 5

TARGET = "avg_delay_minutes_next_30m"
ID_COLS = ("ID", "layout_id", "scenario_id")
LAYOUT_KEY = "layout_id"
PRIMARY_GROUP_COL = "scenario_id"

TRAIN_PATH = data_path("train.csv")
TEST_PATH = data_path("test.csv")
LAYOUT_PATH = data_path("layout_info.csv")
SAMPLE_SUBMISSION_PATH = data_path("sample_submission.csv")
