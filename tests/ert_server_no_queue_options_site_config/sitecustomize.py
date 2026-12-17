import sys
from pathlib import Path

if Path(sys.argv[0]).name == "_ert_server_main.py":
    sys.path.insert(0, str(Path(__file__).parents[2]))
    from tests.site_config_patch import patch_site_config_with_no_queue_options

    patch_site_config_with_no_queue_options().start()
