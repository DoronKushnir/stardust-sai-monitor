# Scripts in reproduce/ named *_test.py are analyses, not unit tests; they read
# the ACE-FTS release extracts, which are not shipped.
collect_ignore = ["reproduce/ace_spike_test.py"]
