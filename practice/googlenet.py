import torch
from torch import nn
from src.data.fashion_mnist import load_fashion_mnist
from src.training.trainer import train
from src.logger.logger import init_logger


def conv_bn_relu(in_channels, out_channels, kernel_size, stride=1, padding=None):
    if padding is None:
        padding = kernel_size // 2
    return nn.Sequential(
        nn.Conv2d(in_channels, out_channels, kernel_size, stride, padding, bias=False),
        nn.BatchNorm2d(out_channels),
        nn.ReLU(inplace=True),
    )


class Inception(nn.Module):
    def __init__(self, in_channels, c1, c3_reduce, c3, c5_reduce, c5, pool_proj):

        super().__init__()
        self.branch1 = conv_bn_relu(in_channels, c1, kernel_size=1)

        self.branch2 = nn.Sequential(
            conv_bn_relu(in_channels, c3_reduce, kernel_size=1),
            conv_bn_relu(c3_reduce, c3, kernel_size=3),
        )

        self.branch3 = nn.Sequential(
            conv_bn_relu(in_channels, c5_reduce, kernel_size=1),
            conv_bn_relu(c5_reduce, c5, kernel_size=5),
        )

        self.branch4 = nn.Sequential(
            nn.MaxPool2d(kernel_size=3, stride=1, padding=1),
            conv_bn_relu(in_channels, pool_proj, kernel_size=1),
        )

    def forward(self, X):
        return torch.cat(
            [self.branch1(X), self.branch2(X), self.branch3(X), self.branch4(X)], dim=1
        )


class GoogLeNet(nn.Module):
    def __init__(self, num_classes):
        super().__init__()
        self.stem = nn.Sequential(
            conv_bn_relu(1, 64, kernel_size=7, stride=2),
            nn.MaxPool2d(kernel_size=3, stride=2, ceil_mode=True),
            conv_bn_relu(64, 64, kernel_size=1),
            conv_bn_relu(64, 192, kernel_size=3),
            nn.MaxPool2d(kernel_size=3, stride=2, ceil_mode=True),
        )

        self.inception3a = Inception(192, 64, 96, 128, 16, 32, 32)
        self.inception3b = Inception(256, 128, 128, 192, 32, 96, 64)
        self.pool3 = nn.MaxPool2d(kernel_size=3, stride=2, ceil_mode=True)

        self.inception4a = Inception(480, 192, 96, 208, 16, 48, 64)
        self.inception4b = Inception(512, 160, 112, 224, 24, 64, 64)
        self.pool4 = nn.MaxPool2d(kernel_size=3, stride=2, ceil_mode=True)

        self.inception5a = Inception(512, 256, 160, 320, 32, 128, 128)

        self.head = nn.Sequential(
            nn.AdaptiveAvgPool2d((1, 1)),
            nn.Flatten(),
            nn.Dropout(0.2),
            nn.Linear(832, num_classes),
        )

        self._init_weight()

    def _init_weight(self):
        for m in self.modules():
            if isinstance(m, nn.Conv2d):
                nn.init.kaiming_normal_(m.weight, mode="fan_out", nonlinearity="relu")
                if m.bias is not None:
                    nn.init.zeros_(m.bias)
            elif isinstance(m, nn.Linear):
                nn.init.kaiming_normal_(m.weight, nonlinearity="relu")
                nn.init.zeros_(m.bias)
            elif isinstance(m, nn.BatchNorm2d):
                nn.init.ones_(m.weight)
                nn.init.zeros_(m.bias)

    def forward(self, X):
        X = self.stem(X)
        X = self.inception3a(X)
        X = self.inception3b(X)
        X = self.pool3(X)
        X = self.inception4a(X)
        X = self.inception4b(X)
        X = self.pool4(X)
        X = self.inception5a(X)
        return self.head(X)


def main():
    batch_size = 128
    optim_kwargs = {"lr": 0.1}
    num_epoch = 10

    train_iter, test_iter = load_fashion_mnist(
        batch_size=batch_size, resize=(224, 224)
    )

    googlenet = GoogLeNet(10)
    optimizer = torch.optim.SGD
    loss_fn = nn.CrossEntropyLoss()
    with init_logger("googlenet_train") as logger:
        history = train(
            googlenet,
            train_iter,
            test_iter,
            optimizer,
            optim_kwargs,
            loss_fn,
            num_epoch,
            logger=logger,
        )


if __name__ == "__main__":
    main()
