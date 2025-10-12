from recbole.data import create_dataset, data_preparation
from recbole.trainer import Trainer
from recbole.config.configurator import Config
from recbole.utils import init_seed, init_logger
from logging import getLogger

from model.DreamRec import DreamRec


config_file_list = [
    "configs/common.yaml",
    "configs/semantic.yaml",
    "configs/dataset/beauty.yaml",
    "configs/model/dreamrec.yaml",
]

config = Config(model=DreamRec, config_file_list=config_file_list)

init_seed(config['seed'], config['reproducibility'])

init_logger(config)
logger = getLogger()
logger.info(config)

dataset = create_dataset(config)
train_data, valid_data, test_data = data_preparation(config, dataset)
logger.info(dataset)

model = DreamRec(config, train_data.dataset)
trainer = Trainer(config, model)
best_valid_score, best_valid_result = trainer.fit(train_data, valid_data)
test_result = trainer.evaluate(test_data)
logger.info(test_result)

print(f"Best valid score: {best_valid_score}, best valid result: {best_valid_result}")
print(f"Test result: {test_result}")