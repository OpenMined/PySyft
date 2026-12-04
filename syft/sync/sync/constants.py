CACHE_DIR = ".cache"

OWNER_FILE_HASHES_FILENAME = "owner_file_hashes.json"
ROLLING_STATE_FILENAME = "rolling_state.json"

# The checkpoint state a DS saves for each DO it receives files from, its
# checkpoint and its rolling state, on its Drive and in
# <syftbox>/CACHE_DIR/WATCHER_CHECKPOINT_STATE_DIR/<do email>/ on its local disk.
WATCHER_CHECKPOINT_STATE_DIR = "watcher_checkpoint_state"
WATCHER_CHECKPOINT_FILE_NAME = "checkpoint.tar.gz"
WATCHER_ROLLING_STATE_FILE_NAME = "rolling_state.tar.gz"
