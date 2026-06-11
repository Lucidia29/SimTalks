"""Coupling operators (first-class citizens, docs/ARCHITECTURE.md).

One module per physics pair. Operators only read both sides' state,
compute the exchange, and write back — no physics models hide here.
"""
