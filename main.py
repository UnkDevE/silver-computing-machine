import resource
import sys
from random import randint

import torch
import multiprocessing
import toml

# set ulimit
resource.setrlimit(
    resource.RLIMIT_CORE,
    (resource.RLIM_INFINITY, resource.RLIM_INFINITY))

torch.backends.cudnn.deterministic = True
# torch.use_deterministic_algorithms(True, warn_only=True)
GENERATOR_SEED = randint(0, sys.maxsize)

MAN_STR = """
args - (1) config.toml <- configuration of model and params
                please see default_config.toml.
     - (2) test_edits.toml <- which datasets
            to test and edit, please see default_test.toml

flags list-datasets <- list all datasets that you can use
        in the root directory of config.toml used for
        specifying datasets for edits.

usage examples:
    uv run --env-file .env main.py config.toml edit.toml
    uv run --env-file .env main.py config.toml edit.toml list-datasets
    ./run.sh <- convenience wrapper, uses defaults and probably easiest to use

outputs:
    (1) test_output.json <- all edit and training tests are outputted here
    (2) spline_acc.json  <- spline equivalence from gpu to scipy test
    (2) spline_acc.json  <- spline equivalence from gpu to scipy test
"""

if __name__ == "__main__":
    multiprocessing.set_start_method('spawn')
    from src import testing_and_output as to
    if len(sys.argv) >= 3:
        config = {}
        edits = {}
        print(sys.argv)
        try:
            config = toml.load(sys.argv[1])
            edits = toml.load(sys.argv[2])
        except toml.TomlDecodeError or FileNotFoundError as e:
            print("""invalid toml file exiting...
                  {}""".format(e))
            print(MAN_STR)
            exit()

        print(edits)
        # for reproduciblity purposes
        if config["run_params"]["seed"] != 0:
            GENERATOR_SEED = config["run_params"]["seed"]

        torch.manual_seed(GENERATOR_SEED)
        torch.cuda.manual_seed(GENERATOR_SEED)
        print("MANUAL SANITY CHECK RANDOM SEED IS {}".
              format(str(GENERATOR_SEED)))
        print("REPRODUCEABLE RANDOM SEED IS: {}".
              format(str(torch.initial_seed())))
        if len(sys.argv) > 3 and sys.argv[3] == "list-datasets":
            to.model_test_batch(config, edits, list_ds=True)
        else:
            to.model_test_batch(config, edits)
    else:
        print(MAN_STR)
