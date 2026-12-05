import time
import torch

# from src.logger.logger import init_logger
import logging


def evaluate_accuracy(net, data_iter):
    device = next(net.parameters()).device

    with torch.no_grad():
        net.eval()
        n_corrects, n_samples = 0, 0
        for X, y in data_iter:
            X, y = X.to(device, non_blocking=True), y.to(device, non_blocking=True)
            y_hat = net(X)
            n_corrects += (torch.argmax(y_hat, dim=1) == y).sum().item()
            n_samples += y.numel()

    return n_corrects / n_samples


def train(
    net: torch.nn.Module,
    train_iter: torch.utils.data.DataLoader,
    test_iter: torch.utils.data.DataLoader,
    optimizer_cls,
    optim_kwargs: dict,
    loss_fn: torch.nn.Module,
    num_epochs: int,
    logger=None,
):
    if logger is None:
        logger = logging.getLogger("train.noop")
        logger.addHandler(logging.NullHandler())

    if torch.cuda.is_available():
        logger.info("cuda available")
        device = torch.device("cuda")
    else:
        logger.info("cuda is not available")
        device = torch.device("cpu")
    net.to(device)
    optimizer = optimizer_cls(net.parameters(), **optim_kwargs)
    logger.info("net will train on %s", device)
    t_start = time.perf_counter()

    history = {"total_loss": [], "test_acc": [], "train_acc": []}

    for epoch in range(num_epochs):
        net.train()
        logger.info("training %d/%d", epoch + 1, num_epochs)
        total_loss, train_sum_acc, n_samples = 0, 0, 0
        num_batchs = len(train_iter)
        for i, (X, y) in enumerate(train_iter):
            optimizer.zero_grad()
            X, y = X.to(device, non_blocking=True), y.to(device, non_blocking=True)
            y_hat = net(X)
            l = loss_fn(y_hat, y)
            l.backward()
            optimizer.step()

            with torch.no_grad():
                total_loss += l.item() * X.shape[0]
                train_sum_acc += (torch.argmax(y_hat, dim=1) == y).sum().item()
                n_samples += y.numel()

                if (i + 1) % (max(1, num_batchs // 5)) == 0 or i == num_batchs - 1:
                    train_loss = total_loss / n_samples
                    train_acc = train_sum_acc / n_samples
                    logger.info(
                        "batch:%d/%d total loss:%.3f train acc:%.3f",
                        i + 1,
                        num_batchs,
                        train_loss,
                        train_acc,
                    )

        test_acc = evaluate_accuracy(net, test_iter)
        history["total_loss"].append(total_loss / n_samples)
        history["test_acc"].append(test_acc)
        history["train_acc"].append(train_sum_acc / n_samples)

    time_epoch_train = time.perf_counter() - t_start

    logger.info("training complete")
    logger.info(
        "final result:total loss:%.3f test acc:%.3f train acc:%.3f",
        history["total_loss"][-1],
        history["test_acc"][-1],
        history["train_acc"][-1],
    )
    hours, remainder = divmod(int(time_epoch_train), 3600)
    minutes, seconds = divmod(remainder, 60)
    logger.info("total time taken:%dh %02dm %02ds", hours, minutes, seconds)

    return history
