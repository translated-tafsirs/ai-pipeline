"""Pipeline nodes.

Every node is a thin adapter between Pocket Flow and the services:

* ``prep_async``  — read what you need from the shared store
* ``exec_async``  — do the work (render prompt, call LLM, run CPU code)
* ``post_async``  — write results back, return the next action string

Each file's module docstring states the node's role, what it READS and
WRITES (keys from store.py), which prompt it renders, and how it behaves
in degraded mode. Start at flow.py to see how they connect.
"""
