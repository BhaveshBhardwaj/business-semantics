import sys
from pathlib import Path

STUDENT_RESOURCE = Path(__file__).resolve().parents[1]
sys.path[:0] = [
    str(STUDENT_RESOURCE / "code" / "business_entity_resolution"),
    str(STUDENT_RESOURCE / "frontend"),
]
