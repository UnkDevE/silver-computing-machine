import sys
from random import randint
import torch
import multiprocessing
import toml

torch.backends.cudnn.deterministic = True
# torch.use_deterministic_algorithms(True, warn_only=True)
GENERATOR_SEED = randint(0, sys.maxsize)

if __name__ == "__main__":
    multiprocessing.set_start_method('spawn')
    from src import testing_and_output as to
    if len(sys.argv) > 2:
        config = {}
        try:
            config = toml.load(sys.argv[1])
            edits = toml.load(sys.argv[2])
        except (toml.TomlDecodeError):
            print("invalid toml file exiting...")
            print("""args - (1) config.toml <- configuration of model and params
                            please see default_config.toml.
                          - (2) test_edits.toml <- which datasets
                                to test and edit, please see default_test.toml
            """)

        # for reproduciblity purposes
        if config["run_params"]["seed"] != 0:
            GENERATOR_SEED = config["run_params"]["seed"]

        torch.manual_seed(GENERATOR_SEED)
        torch.cuda.manual_seed(GENERATOR_SEED)
        print("MANUAL SANITY CHECK RANDOM SEED IS {}".
              format(str(GENERATOR_SEED)))
        print("REPRODUCEABLE RANDOM SEED IS: {}".
              format(str(torch.initial_seed())))

        to.model_test_batch(config, edits, seed=GENERATOR_SEED)
    else:
        print("""args - (1) config.toml <- configuration of model and params
                        please see default_config.toml.
                      - (2) test_edits.toml <- which datasets
                            to test and edit, please see default_test.toml
        """)
