# Rectangular region of the Colorado Front Range
SOUTH, NORTH = 38.30, 41.21
WEST,  EAST  = -105.99, -104.42

# Timespan of the data
START_DATE = '1992-01-01'
END_DATE   = '2020-12-31'

# Paths for data
PROJECT_PATH = '/Users/grantthurman/Projects/wildfire-predictor/'
RAW_DATA_PATH = PROJECT_PATH + 'data/raw/'
PROCESSED_DATA_PATH = PROJECT_PATH + 'data/processed/'

# Time split (70% training, 15% validation, 15% testing)
TRAIN_SPLIT = 0.70
VAL_SPLIT   = 0.85

# Number of days in each input window
WINDOW = 7

# Variables in the features file
WEATHER_VARS = ['tmmx','tmmn','rmax','rmin','vs','pr','vpd','erc','bi','fm100','fm1000']
TERRAIN_VARS = ['elev', 'steep']

# Calendar features
CALENDAR_VARS = ['weekend', 'holiday']
