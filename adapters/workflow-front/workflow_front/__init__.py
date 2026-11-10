"""A front for a workflow server that vramux runs only while work is queued.

vramux decides when the stack holds the card. This program is what its
clients talk to instead: it listens on the entry's `front_port` and speaks
the workflow server's own HTTP API there, whether the stack is running or
not — answering from what it has kept while the stack is stopped, forwarding
while it runs, and turning each `POST /prompt` into a render job on vramux.

It is a separate process and shares no code with vramux. Everything it
knows about the card it asks over vramux's public routes (`core.py`), and
everything it reads from the stack it reads over the stack's own API.
"""
