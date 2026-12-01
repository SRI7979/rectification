"""Import the diagnostic scorer beside the historical olmoe/evaluate.py under a distinct name."""
import importlib.util
from shared import HERE
spec=importlib.util.spec_from_file_location('rectification_phase6_sideinfo_evaluate',HERE/'evaluate.py')
module=importlib.util.module_from_spec(spec)
spec.loader.exec_module(module)
streams=module.streams
provenance=module.provenance
metric=module.metric
documents=module.documents
wire_test=module.wire_test
