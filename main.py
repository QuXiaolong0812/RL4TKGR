"""Train and evaluate RL4TKGR on temporal knowledge graph datasets."""

import argparse
import logging
import os
import pickle
import random
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader

from dataset.baseDataset import QuadruplesDataset, baseDataset
from model.agent import Agent
from model.environment import Env
from model.episode import Episode
from model.policyGradient import PG
from utils.logger import set_logger
from utils.tester import Tester
from utils.trainer import Trainer


DEFAULT_DATA_PATH = "data/ICEWS14"


def parse_args(args=None):
    """Parse command-line options for training and evaluation."""
    parser = argparse.ArgumentParser(
        description="Train and evaluate the RL4TKGR temporal knowledge graph model."
    )
    parser.add_argument("--cuda", action="store_true", help="Use CUDA when it is available.")
    parser.add_argument(
        "--data_path",
        type=str,
        default=DEFAULT_DATA_PATH,
        help="Directory containing train.txt, valid.txt, test.txt, and stat.txt.",
    )
    parser.add_argument("--do_train", action="store_true", help="Run model training.")
    parser.add_argument("--do_test", action="store_true", help="Run evaluation on test.txt.")
    parser.add_argument(
        "--save_path",
        default="outputs",
        type=str,
        help="Directory for logs and checkpoints.",
    )
    parser.add_argument(
        "--load_model_path",
        default=None,
        type=str,
        help="Optional checkpoint to load before training or evaluation.",
    )
    parser.add_argument("--seed", default=42, type=int, help="Random seed.")

    training_group = parser.add_argument_group("training options")
    training_group.add_argument("--batch_size", default=512, type=int, help="Training batch size.")
    training_group.add_argument("--max_epochs", default=400, type=int, help="Maximum number of epochs.")
    training_group.add_argument(
        "--num_workers", default=0, type=int, help="DataLoader worker processes."
    )
    training_group.add_argument("--valid_epoch", default=30, type=int, help="Validation interval in epochs.")
    training_group.add_argument("--lr", default=0.001, type=float, help="Adam learning rate.")
    training_group.add_argument(
        "--weight_decay", default=1e-5, type=float, help="Adam weight decay."
    )
    training_group.add_argument("--save_epoch", default=30, type=int, help="Checkpoint interval in epochs.")
    training_group.add_argument(
        "--clip_gradient", default=10.0, type=float, help="Gradient-norm clipping threshold."
    )

    testing_group = parser.add_argument_group("evaluation options")
    testing_group.add_argument("--test_batch_size", default=1, type=int, help="Evaluation batch size.")
    testing_group.add_argument("--beam_size", default=100, type=int, help="Beam width for path search.")
    testing_group.add_argument(
        "--test_inductive", action="store_true", help="Evaluate only queries containing unseen entities."
    )
    testing_group.add_argument("--IM", action="store_true", help="Enable inductive-mean updates during testing.")
    testing_group.add_argument("--mu", default=0.1, type=float, help="Inductive-mean update coefficient.")

    model_group = parser.add_argument_group("model options")
    model_group.add_argument("--ent_dim", default=100, type=int, help="Entity embedding dimension.")
    model_group.add_argument("--rel_dim", default=100, type=int, help="Relation embedding dimension.")
    model_group.add_argument("--state_dim", default=100, type=int, help="LSTM hidden-state dimension.")
    model_group.add_argument("--hidden_dim", default=100, type=int, help="MLP hidden-layer dimension.")
    model_group.add_argument("--time_dim", default=20, type=int, help="Temporal embedding dimension.")
    model_group.add_argument(
        "--entities_embeds_method",
        default="dynamic",
        choices=("dynamic", "static"),
        help="Entity representation method.",
    )
    model_group.add_argument(
        "--state_actions_path",
        default="state_actions_space.pkl",
        type=str,
        help="Optional precomputed candidate-action file within data_path.",
    )
    model_group.add_argument("--path_length", default=3, type=int, help="Maximum reasoning-path length.")
    model_group.add_argument("--max_action_num", default=50, type=int, help="Maximum candidate actions per step.")
    model_group.add_argument("--Lambda", default=0.0, type=float, help="Reactive-baseline update rate.")
    model_group.add_argument("--Gamma", default=0.95, type=float, help="Discount factor.")
    model_group.add_argument("--Ita", default=0.01, type=float, help="Entropy-regularization coefficient.")
    model_group.add_argument("--Zita", default=0.9, type=float, help="Entropy-regularization decay factor.")

    return parser.parse_args(args)


def set_random_seed(seed, use_cuda):
    """Seed Python, NumPy, and PyTorch random-number generators."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if use_cuda:
        torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


def validate_args(args):
    """Validate user-supplied paths and model dimensions before execution."""
    if not args.do_train and not args.do_test:
        raise ValueError("Specify at least one action: --do_train and/or --do_test.")
    if args.time_dim > args.ent_dim:
        raise ValueError("--time_dim must not exceed --ent_dim for dynamic embeddings.")
    if args.test_batch_size != 1 and args.IM:
        raise ValueError("--IM requires --test_batch_size 1.")

    required_files = ("train.txt", "valid.txt", "test.txt", "stat.txt")
    data_path = Path(args.data_path)
    missing_files = [file_name for file_name in required_files if not (data_path / file_name).is_file()]
    if missing_files:
        missing = ", ".join(missing_files)
        raise FileNotFoundError(f"Dataset directory '{data_path}' is missing: {missing}.")


def get_model_config(args, num_ent, num_rel):
    """Build the model configuration shared by the agent and environment."""
    return {
        "cuda": args.cuda,
        "batch_size": args.batch_size,
        "num_ent": num_ent,
        "num_rel": num_rel,
        "ent_dim": args.ent_dim,
        "rel_dim": args.rel_dim,
        "time_dim": args.time_dim,
        "state_dim": args.state_dim,
        "action_dim": args.ent_dim + args.rel_dim,
        "mlp_input_dim": args.ent_dim + args.rel_dim + args.ent_dim,
        "mlp_hidden_dim": args.hidden_dim,
        "path_length": args.path_length,
        "max_action_num": args.max_action_num,
        "lambda": args.Lambda,
        "gamma": args.Gamma,
        "ita": args.Ita,
        "zita": args.Zita,
        "beam_size": args.beam_size,
        "entities_embeds_method": args.entities_embeds_method,
    }


def create_dataloader(dataset, batch_size, shuffle, num_workers):
    """Construct a DataLoader with the project-wide defaults."""
    return DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=shuffle,
        num_workers=num_workers,
    )


def load_state_action_space(data_path, file_name):
    """Load optional precomputed actions; return None when no cache is provided."""
    state_actions_path = Path(data_path) / file_name
    if not state_actions_path.is_file():
        return None
    with state_actions_path.open("rb") as file_handle:
        return pickle.load(file_handle)


def load_checkpoint(episode, optimizer, checkpoint_path, use_cuda):
    """Load a model checkpoint and its optimizer state."""
    map_location = "cuda" if use_cuda else "cpu"
    checkpoint = torch.load(checkpoint_path, map_location=map_location)
    episode.load_state_dict(checkpoint["model_state_dict"])
    if "optimizer_state_dict" in checkpoint:
        optimizer.load_state_dict(checkpoint["optimizer_state_dict"])
    logging.info("Loaded checkpoint from %s", checkpoint_path)


def main(args):
    """Execute the requested training and evaluation workflow."""
    args.cuda = bool(args.cuda and torch.cuda.is_available())
    validate_args(args)
    set_random_seed(args.seed, args.cuda)

    os.makedirs(args.save_path, exist_ok=True)
    set_logger(args)
    if not args.cuda:
        logging.info("Running on CPU. Pass --cuda on a CUDA-enabled system to use a GPU.")

    data_path = Path(args.data_path)
    base_data = baseDataset(
        data_path / "train.txt",
        data_path / "test.txt",
        data_path / "stat.txt",
        data_path / "valid.txt",
    )
    train_dataset = QuadruplesDataset(base_data.trainQuadruples, base_data.num_r)
    valid_dataset = QuadruplesDataset(base_data.validQuadruples, base_data.num_r)
    test_dataset = QuadruplesDataset(base_data.testQuadruples, base_data.num_r)

    train_dataloader = create_dataloader(
        train_dataset, args.batch_size, shuffle=True, num_workers=args.num_workers
    )
    valid_dataloader = create_dataloader(
        valid_dataset, args.test_batch_size, shuffle=False, num_workers=args.num_workers
    )
    test_dataloader = create_dataloader(
        test_dataset, args.test_batch_size, shuffle=False, num_workers=args.num_workers
    )

    config = get_model_config(args, base_data.num_e, base_data.num_r)
    logging.info("Model configuration: %s", config)
    logging.info("Command-line arguments: %s", args)

    agent = Agent(config)
    environment = Env(base_data.allQuadruples, config, load_state_action_space(data_path, args.state_actions_path))
    episode = Episode(environment, agent, config)
    if args.cuda:
        episode = episode.cuda()

    policy_gradient = PG(config)
    optimizer = torch.optim.Adam(episode.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    if args.load_model_path:
        checkpoint_path = Path(args.load_model_path)
        if not checkpoint_path.is_file():
            raise FileNotFoundError(f"Checkpoint not found: {checkpoint_path}.")
        load_checkpoint(episode, optimizer, checkpoint_path, args.cuda)

    trainer = Trainer(episode, policy_gradient, optimizer, args)
    tester = Tester(episode, args, base_data.train_entities, base_data.RelEntCooccurrence)

    if args.do_train:
        logging.info("Starting training.")
        for epoch in range(1, args.max_epochs + 1):
            loss, reward = trainer.train_epoch(train_dataloader, len(train_dataset))
            logging.info("Epoch %d/%d | loss=%.6f | reward=%.6f", epoch, args.max_epochs, loss, reward)

            if epoch % args.save_epoch == 0:
                trainer.save_model(f"checkpoint_{epoch}.pth")
            if epoch % args.valid_epoch == 0:
                metrics = tester.test(valid_dataloader, len(valid_dataset), base_data.skip_dict, config["num_ent"])
                logging.info("Validation metrics at epoch %d: %s", epoch, metrics)

        trainer.save_model()

    if args.do_test:
        logging.info("Starting evaluation.")
        metrics = tester.test(test_dataloader, len(test_dataset), base_data.skip_dict, config["num_ent"])
        logging.info("Test metrics: %s", metrics)


if __name__ == "__main__":
    main(parse_args())
