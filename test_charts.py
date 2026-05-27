import sys
import os
sys.path.append('scripts')
from render_extended_charts import create_storage_chart, create_latency_chart, create_cloud_streaming_chart

print("Generating RU storage")
create_storage_chart("ru", animated=False)
print("Generating RU latency")
create_latency_chart("ru", animated=False)
print("Generating RU cloud streaming")
create_cloud_streaming_chart("ru", animated=False)
print("Done")
