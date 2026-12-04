"""
bob_experiments/tests/conftest.py
Configuration pytest pour les tests des agents RL.
"""
import sys
import os

# Ajout des répertoires nécessaires au path
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "../.."))
