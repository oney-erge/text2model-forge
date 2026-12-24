"""How long a test waits for a background job.

A passing test stops waiting the moment the job is done, so this costs nothing. It only has to outlast a machine that is
busy with something else, such as the rest of the suite in other processes.
"""

PATIENCE = 90.0
