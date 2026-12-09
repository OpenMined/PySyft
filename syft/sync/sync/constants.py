CACHE_DIR = ".cache"

OWNER_FILE_HASHES_FILENAME = "owner_file_hashes.json"
ROLLING_STATE_FILENAME = "rolling_state.json"

# The checkpoint state a DS saves for each DO it receives files from, its
# checkpoint and its rolling state. On its local disk it is a folder,
# <syftbox>/CACHE_DIR/WATCHER_CHECKPOINT_STATE_DIR/<do email>/, with a JSON file
# for each and their content files. On its Drive it is a tar.gz of each, with
# these names.
WATCHER_CHECKPOINT_STATE_DIR = "watcher_checkpoint_state"
WATCHER_CHECKPOINT_FILE_NAME = "checkpoint.tar.gz"
WATCHER_ROLLING_STATE_FILE_NAME = "rolling_state.tar.gz"
# The events messages a DS downloads from a DO wait in
# <syftbox>/CACHE_DIR/WATCHER_MESSAGES_DIR/<do email>/ until it has read them.
WATCHER_MESSAGES_DIR = "watcher_messages"
