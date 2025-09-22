import datetime
from pathlib import Path


class Utils:
    def __init__(self, executing_script: Path, existing_iteration_dir: Path = None):
        if not existing_iteration_dir:

            iteration_dir = Path('./iteration')
            if not iteration_dir.exists():
                iteration_dir.mkdir()

            # make a folder in iterationdir with current timestamp then copy this file there
            current_timestamp = str(datetime.datetime.now().strftime("%Y%m%dT%H%M%S"))
            iteration_dir = iteration_dir / current_timestamp
            iteration_dir.mkdir()
            self.iteration_dir = iteration_dir
        else:
            self.iteration_dir = existing_iteration_dir
        self.iteration_dir.joinpath('script.py').write_text(open(executing_script).read())
