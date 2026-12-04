# Dataset flow

**Creating a dataset (DO)**:

```python
do_manager.create_dataset(
    name="my dataset",
    mock_path="/path/to/mock/data",      # Public mock data
    private_path="/path/to/private/data", # Private data (never leaves DO)
    summary="Dataset description",
    users=[ds_email],  # Who can access
)
```

**Reading a dataset (DS)**:

```python
ds_manager.sync()  # Pull available datasets
datasets = ds_manager.datasets.get_all()
dataset = ds_manager.datasets.get("my dataset", datasite=do_email)
# Only mock_files are available to DS, private_files stay with DO
```

The DS finds a dataset folder the DO shared in Drive's changes feed first, which each `sync()`
reads. The feed shows a new share within seconds, while Drive's search took 1-2 minutes on a
Workspace account. Search stays the fallback, for folders shared before the client started. When
the DO deletes a dataset or stops sharing it, the feed reports the folder as removed.
