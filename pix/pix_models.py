from torch import nn as nn
import torch

"""

Stride: Stride is the number of pixels by which the filter moves in the image. A larger stride means smaller(fewer) feature maps, while a smaller stride results in larger (more) feature maps. Increases output resolution.
Padding: Padding is the number of pixels added to the edges of an image to preserve its spatial size after convolution. Decreases output size. Applied on all edges, so padding=1 is applied on the left and right edge, so output image is reduced in size by 2 pixels.

"""


class NrPongPixModelV1_32(nn.Module):
    def __init__(self, in_channels=1, hidden_channels=3, out_channels=3):
        super().__init__()
        self.stacked_layers = nn.Sequential(
            nn.ConvTranspose2d(in_channels=in_channels, out_channels=hidden_channels * 4, kernel_size=4, padding=0, stride=1),
            nn.BatchNorm2d(hidden_channels * 4),
            nn.ReLU(),

            nn.ConvTranspose2d(in_channels=hidden_channels * 4, out_channels=hidden_channels * 8, kernel_size=10, padding=0, stride=1),
            nn.BatchNorm2d(hidden_channels * 8),
            nn.ReLU(),

            nn.ConvTranspose2d(in_channels=hidden_channels * 8, out_channels=hidden_channels * 8, kernel_size=4, padding=0, stride=1),
            nn.BatchNorm2d(hidden_channels * 8),
            nn.ReLU(),

            nn.ConvTranspose2d(in_channels=hidden_channels * 8, out_channels=hidden_channels * 8, kernel_size=4, padding=0, stride=1),
            nn.BatchNorm2d(hidden_channels * 8),
            nn.ReLU(),

            nn.ConvTranspose2d(in_channels=hidden_channels * 8, out_channels=hidden_channels * 4, kernel_size=8, padding=0, stride=1),
            nn.BatchNorm2d(hidden_channels * 4),
            nn.ReLU(),

            nn.ConvTranspose2d(in_channels=hidden_channels * 4, out_channels=out_channels, kernel_size=4, padding=0, stride=1),
            nn.BatchNorm2d(out_channels),
            nn.Sigmoid(),
        )

    def forward(self, x):
        return self.stacked_layers(x)
    
# order of ops: -> CONV/FC -> BatchNorm -> ReLu(or other activation) -> Dropout -> CONV/FC -  https://stackoverflow.com/questions/39691902/ordering-of-batch-normalization-and-dropout    
def upscaler(in_channels=1, out_channels=1, kernel_size=4, padding=0, stride=1, activation_cls=nn.ReLU, dropout_prob=0.0, bias: bool = True, include_batch_norm:bool=True ):
    result = nn.Sequential(
        nn.ConvTranspose2d(in_channels=in_channels, out_channels=out_channels, kernel_size=kernel_size, padding=padding, stride=stride, bias = bias),
    )

    if include_batch_norm:
        result += nn.Sequential(nn.BatchNorm2d(out_channels))

    result += nn.Sequential(activation_cls())

    if dropout_prob > 0:
        result += nn.Sequential(nn.Dropout2d(p=dropout_prob))

    return result

class NrPongPixModelV1_32_Modular(nn.Module):
    def __init__(self, 
                 in_channels            = 1, 
                 hidden_channels        = 3, 
                 out_channels           = 1, 

                 early_hc_koef          = 4,
                 middle_hc_koef         = 8,
                 late_hc_koef           = 4,

                 n_middle_layers        = 2, 

                 in_kernel_size         = 4, 
                 early_kernel_size      = 10,
                 middle_kernel_size     = 4, 
                 late_kernel_size       = 8,
                 out_kernel_size        = 4, 

                 hidden_activation_cls  = nn.ReLU,

                 dropout_prob           = 0.0
                 ):
        super().__init__()
        self.stacked_layers = nn.Sequential(
            upscaler(in_channels = in_channels,                        out_channels = hidden_channels*early_hc_koef,   kernel_size = in_kernel_size,        activation_cls=hidden_activation_cls, dropout_prob=dropout_prob),
            upscaler(in_channels = hidden_channels*early_hc_koef,      out_channels = hidden_channels*middle_hc_koef,  kernel_size = early_kernel_size,     activation_cls=hidden_activation_cls, dropout_prob=dropout_prob),
          *[upscaler(in_channels = hidden_channels*middle_hc_koef,     out_channels = hidden_channels*middle_hc_koef,  kernel_size = middle_kernel_size,    activation_cls=hidden_activation_cls, dropout_prob=dropout_prob) for _ in range(n_middle_layers)],
            upscaler(in_channels = hidden_channels*middle_hc_koef,     out_channels = hidden_channels*late_hc_koef,    kernel_size = late_kernel_size,      activation_cls=hidden_activation_cls, dropout_prob=dropout_prob),
            upscaler(in_channels = hidden_channels*late_hc_koef,       out_channels = out_channels,                    kernel_size = out_kernel_size,       activation_cls=nn.Sigmoid           , dropout_prob=dropout_prob),
        )

    def forward(self, x):
        return self.stacked_layers(x)


class NrPongPixModelV1_64(nn.Module):
    def __init__(self, in_channels=1, hidden_channels=3, out_channels=3):
        super().__init__()
        self.stacked_layers = nn.Sequential(
            nn.ConvTranspose2d(in_channels=in_channels, out_channels=hidden_channels * 4, kernel_size=8, padding=0, stride=1),
            nn.BatchNorm2d(hidden_channels * 4),
            nn.ReLU(),

            nn.ConvTranspose2d(in_channels=hidden_channels * 4, out_channels=hidden_channels * 8, kernel_size=9, padding=0, stride=1),
            nn.BatchNorm2d(hidden_channels * 8),
            nn.ReLU(),

            nn.ConvTranspose2d(in_channels=hidden_channels * 8, out_channels=hidden_channels * 8, kernel_size=16, padding=0, stride=1),
            nn.BatchNorm2d(hidden_channels * 8),
            nn.ReLU(),

            nn.ConvTranspose2d(in_channels=hidden_channels * 8, out_channels=hidden_channels * 8, kernel_size=16, padding=0, stride=1),
            nn.BatchNorm2d(hidden_channels * 8),
            nn.ReLU(),

            nn.ConvTranspose2d(in_channels=hidden_channels * 8, out_channels=hidden_channels * 4, kernel_size=9, padding=0, stride=1),
            nn.BatchNorm2d(hidden_channels * 4),
            nn.ReLU(),

            nn.ConvTranspose2d(in_channels=hidden_channels * 4, out_channels=out_channels, kernel_size=8, padding=0, stride=1),
            nn.BatchNorm2d(out_channels),
            nn.Sigmoid(),
        )

    def forward(self, x):
        return self.stacked_layers(x)


class NrPongPixModelV2_64(nn.Module):
    def __init__(self, in_channels=1, hidden_channels=3, out_channels=3):
        super().__init__()
        self.stacked_layers = nn.Sequential(
            nn.ConvTranspose2d(in_channels=in_channels, out_channels=hidden_channels * 4, kernel_size=16, padding=0, stride=1),
            nn.BatchNorm2d(hidden_channels * 4),
            nn.ReLU(),

            nn.ConvTranspose2d(in_channels=hidden_channels * 4, out_channels=hidden_channels * 4, kernel_size=16, padding=0, stride=1),
            nn.BatchNorm2d(hidden_channels * 4),
            nn.ReLU(),

            nn.ConvTranspose2d(in_channels=hidden_channels * 4, out_channels=hidden_channels * 4, kernel_size=16, padding=0, stride=1),
            nn.BatchNorm2d(hidden_channels * 4),
            nn.ReLU(),

            nn.ConvTranspose2d(in_channels=hidden_channels * 4, out_channels=hidden_channels * 2, kernel_size=13, padding=0, stride=1),
            nn.BatchNorm2d(hidden_channels * 2),
            nn.ReLU(),

            nn.ConvTranspose2d(in_channels=hidden_channels * 2, out_channels=out_channels, kernel_size=4, padding=0, stride=1),
            nn.BatchNorm2d(out_channels),
            nn.Sigmoid(),
        )

    def forward(self, x):
        return self.stacked_layers(x)


class NrPongPixModelV2NormalKernelSizeDist(nn.Module):
    def __init__(self, in_channels=1, hidden_channels=3, out_channels=3):
        super().__init__()
        self.stacked_layers = nn.Sequential(
            nn.ConvTranspose2d(in_channels=in_channels, out_channels=hidden_channels * 2, kernel_size=4, padding=0, stride=1),
            nn.BatchNorm2d(hidden_channels * 2),
            nn.ReLU(),

            nn.ConvTranspose2d(in_channels=hidden_channels * 2, out_channels=hidden_channels * 4, kernel_size=8, padding=0, stride=1),
            nn.BatchNorm2d(hidden_channels * 4),
            nn.ReLU(),

            nn.ConvTranspose2d(in_channels=hidden_channels * 4, out_channels=hidden_channels * 2, kernel_size=41, padding=0, stride=1),
            nn.BatchNorm2d(hidden_channels * 2),
            nn.ReLU(),

            nn.ConvTranspose2d(in_channels=hidden_channels * 2, out_channels=hidden_channels * 2, kernel_size=8, padding=0, stride=1),
            nn.BatchNorm2d(hidden_channels * 2),
            nn.ReLU(),

            nn.ConvTranspose2d(in_channels=hidden_channels * 2, out_channels=out_channels, kernel_size=4, padding=0, stride=1),
            nn.BatchNorm2d(out_channels),
            nn.Sigmoid(),
        )

    def forward(self, x):
        return self.stacked_layers(x)


class NrPongPixModelV2UniformKernelSizeDist(nn.Module):
    def __init__(self, in_channels=1, hidden_channels=3, out_channels=3):
        super().__init__()
        self.hc_multiplier = 5
        self.stacked_layers = nn.Sequential(
            nn.ConvTranspose2d(in_channels=in_channels, out_channels=hidden_channels * self.hc_multiplier, kernel_size=13, padding=0, stride=1),
            nn.BatchNorm2d(hidden_channels * self.hc_multiplier),
            nn.ReLU(),

            nn.ConvTranspose2d(in_channels=hidden_channels * self.hc_multiplier, out_channels=hidden_channels * self.hc_multiplier, kernel_size=13, padding=0, stride=1),
            nn.BatchNorm2d(hidden_channels * self.hc_multiplier),
            nn.ReLU(),

            nn.ConvTranspose2d(in_channels=hidden_channels * self.hc_multiplier, out_channels=hidden_channels * self.hc_multiplier, kernel_size=13, padding=0, stride=1),
            nn.BatchNorm2d(hidden_channels * self.hc_multiplier),
            nn.ReLU(),

            nn.ConvTranspose2d(in_channels=hidden_channels * self.hc_multiplier, out_channels=hidden_channels * self.hc_multiplier, kernel_size=13, padding=0, stride=1),
            nn.BatchNorm2d(hidden_channels * self.hc_multiplier),
            nn.ReLU(),

            nn.ConvTranspose2d(in_channels=hidden_channels * self.hc_multiplier, out_channels=out_channels, kernel_size=13, padding=0, stride=1),
            nn.BatchNorm2d(out_channels),
            nn.Sigmoid(),
        )

    def forward(self, x):
        return self.stacked_layers(x)


class NrPongPixModelV2UniformKernelSizeDistDeeper(nn.Module):
    def __init__(self, in_channels=1, hidden_channels=3, out_channels=3):
        super().__init__()
        self.hc_multiplier = 5
        KERNEL_SIZE = 8  # you cannot put it like self.kernel_size, because torch dynamo/FX would fail
        self.stacked_layers = nn.Sequential(
            nn.ConvTranspose2d(in_channels=in_channels, out_channels=hidden_channels * self.hc_multiplier, kernel_size=4, padding=0, stride=1),
            nn.BatchNorm2d(hidden_channels * self.hc_multiplier),
            nn.ReLU(),

            nn.ConvTranspose2d(in_channels=hidden_channels * self.hc_multiplier, out_channels=hidden_channels * self.hc_multiplier, kernel_size=KERNEL_SIZE, padding=0, stride=1),
            nn.BatchNorm2d(hidden_channels * self.hc_multiplier),
            nn.ReLU(),

            nn.ConvTranspose2d(in_channels=hidden_channels * self.hc_multiplier, out_channels=hidden_channels * self.hc_multiplier, kernel_size=KERNEL_SIZE, padding=0, stride=1),
            nn.BatchNorm2d(hidden_channels * self.hc_multiplier),
            nn.ReLU(),

            nn.ConvTranspose2d(in_channels=hidden_channels * self.hc_multiplier, out_channels=hidden_channels * self.hc_multiplier, kernel_size=KERNEL_SIZE, padding=0, stride=1),
            nn.BatchNorm2d(hidden_channels * self.hc_multiplier),
            nn.ReLU(),

            nn.ConvTranspose2d(in_channels=hidden_channels * self.hc_multiplier, out_channels=hidden_channels * self.hc_multiplier, kernel_size=KERNEL_SIZE, padding=0, stride=1),
            nn.BatchNorm2d(hidden_channels * self.hc_multiplier),
            nn.ReLU(),

            nn.ConvTranspose2d(in_channels=hidden_channels * self.hc_multiplier, out_channels=hidden_channels * self.hc_multiplier, kernel_size=KERNEL_SIZE, padding=0, stride=1),
            nn.BatchNorm2d(hidden_channels * self.hc_multiplier),
            nn.ReLU(),

            nn.ConvTranspose2d(in_channels=hidden_channels * self.hc_multiplier, out_channels=hidden_channels * self.hc_multiplier, kernel_size=KERNEL_SIZE, padding=0, stride=1),
            nn.BatchNorm2d(hidden_channels * self.hc_multiplier),
            nn.ReLU(),

            nn.ConvTranspose2d(in_channels=hidden_channels * self.hc_multiplier, out_channels=hidden_channels * self.hc_multiplier, kernel_size=KERNEL_SIZE, padding=0, stride=1),
            nn.BatchNorm2d(hidden_channels * self.hc_multiplier),
            nn.ReLU(),

            nn.ConvTranspose2d(in_channels=hidden_channels * self.hc_multiplier, out_channels=out_channels, kernel_size=9, padding=0, stride=1),
            nn.BatchNorm2d(out_channels),
            nn.Sigmoid(),
        )

    def forward(self, x):
        return self.stacked_layers(x)


class NrPongPixModelV2LargestAtStartKernelSizeDist(nn.Module):
    def __init__(self, in_channels=1, hidden_channels=3, out_channels=3):
        super().__init__()
        self.hc_multiplier = 5
        self.stacked_layers = nn.Sequential(
            nn.ConvTranspose2d(in_channels=in_channels, out_channels=hidden_channels * self.hc_multiplier, kernel_size=32, padding=0, stride=1),
            nn.BatchNorm2d(hidden_channels * self.hc_multiplier),
            nn.ReLU(),

            nn.ConvTranspose2d(in_channels=hidden_channels * self.hc_multiplier, out_channels=hidden_channels * self.hc_multiplier, kernel_size=16, padding=0, stride=1),
            nn.BatchNorm2d(hidden_channels * self.hc_multiplier),
            nn.ReLU(),

            nn.ConvTranspose2d(in_channels=hidden_channels * self.hc_multiplier, out_channels=hidden_channels * self.hc_multiplier, kernel_size=8, padding=0, stride=1),
            nn.BatchNorm2d(hidden_channels * self.hc_multiplier),
            nn.ReLU(),

            nn.ConvTranspose2d(in_channels=hidden_channels * self.hc_multiplier, out_channels=hidden_channels * self.hc_multiplier, kernel_size=6, padding=0, stride=1),
            nn.BatchNorm2d(hidden_channels * self.hc_multiplier),
            nn.ReLU(),

            nn.ConvTranspose2d(in_channels=hidden_channels * self.hc_multiplier, out_channels=out_channels, kernel_size=3, padding=0, stride=1),
            nn.BatchNorm2d(out_channels),
            nn.Sigmoid(),
        )

    def forward(self, x):
        return self.stacked_layers(x)


class NrPongPixModelV2LargestAtEndKernelSizeDist(nn.Module):
    def __init__(self, in_channels=1, hidden_channels=3, out_channels=3):
        super().__init__()
        self.hc_multiplier = 5
        self.stacked_layers = nn.Sequential(
            nn.ConvTranspose2d(in_channels=in_channels, out_channels=hidden_channels * self.hc_multiplier, kernel_size=3, padding=0, stride=1),
            nn.BatchNorm2d(hidden_channels * self.hc_multiplier),
            nn.ReLU(),

            nn.ConvTranspose2d(in_channels=hidden_channels * self.hc_multiplier, out_channels=hidden_channels * self.hc_multiplier, kernel_size=6, padding=0, stride=1),
            nn.BatchNorm2d(hidden_channels * self.hc_multiplier),
            nn.ReLU(),

            nn.ConvTranspose2d(in_channels=hidden_channels * self.hc_multiplier, out_channels=hidden_channels * self.hc_multiplier, kernel_size=8, padding=0, stride=1),
            nn.BatchNorm2d(hidden_channels * self.hc_multiplier),
            nn.ReLU(),

            nn.ConvTranspose2d(in_channels=hidden_channels * self.hc_multiplier, out_channels=hidden_channels * self.hc_multiplier, kernel_size=16, padding=0, stride=1),
            nn.BatchNorm2d(hidden_channels * self.hc_multiplier),
            nn.ReLU(),

            nn.ConvTranspose2d(in_channels=hidden_channels * self.hc_multiplier, out_channels=out_channels, kernel_size=32, padding=0, stride=1),
            nn.BatchNorm2d(out_channels),
            nn.Sigmoid(),
        )

    def forward(self, x):
        return self.stacked_layers(x)


class NrPongPixModelV2AllSigmoids(nn.Module):
    def __init__(self, in_channels=1, hidden_channels=3, out_channels=3):
        super().__init__()
        self.stacked_layers = nn.Sequential(
            nn.ConvTranspose2d(in_channels=in_channels, out_channels=hidden_channels * 4, kernel_size=16, padding=0, stride=1),
            nn.BatchNorm2d(hidden_channels * 4),
            nn.Sigmoid(),

            nn.ConvTranspose2d(in_channels=hidden_channels * 4, out_channels=hidden_channels * 4, kernel_size=16, padding=0, stride=1),
            nn.BatchNorm2d(hidden_channels * 4),
            nn.Sigmoid(),

            nn.ConvTranspose2d(in_channels=hidden_channels * 4, out_channels=hidden_channels * 4, kernel_size=16, padding=0, stride=1),
            nn.BatchNorm2d(hidden_channels * 4),
            nn.Sigmoid(),

            nn.ConvTranspose2d(in_channels=hidden_channels * 4, out_channels=hidden_channels * 2, kernel_size=13, padding=0, stride=1),
            nn.BatchNorm2d(hidden_channels * 2),
            nn.Sigmoid(),

            nn.ConvTranspose2d(in_channels=hidden_channels * 2, out_channels=out_channels, kernel_size=4, padding=0, stride=1),
            nn.BatchNorm2d(out_channels),
            nn.Sigmoid(),
        )

    def forward(self, x):
        return self.stacked_layers(x)


class NrPongPixModelV2AllReLUs(nn.Module):
    def __init__(self, in_channels=1, hidden_channels=3, out_channels=3):
        super().__init__()
        self.stacked_layers = nn.Sequential(
            nn.ConvTranspose2d(in_channels=in_channels, out_channels=hidden_channels * 4, kernel_size=16, padding=0, stride=1),
            nn.BatchNorm2d(hidden_channels * 4),
            nn.ReLU(),

            nn.ConvTranspose2d(in_channels=hidden_channels * 4, out_channels=hidden_channels * 4, kernel_size=16, padding=0, stride=1),
            nn.BatchNorm2d(hidden_channels * 4),
            nn.ReLU(),

            nn.ConvTranspose2d(in_channels=hidden_channels * 4, out_channels=hidden_channels * 4, kernel_size=16, padding=0, stride=1),
            nn.BatchNorm2d(hidden_channels * 4),
            nn.ReLU(),

            nn.ConvTranspose2d(in_channels=hidden_channels * 4, out_channels=hidden_channels * 2, kernel_size=13, padding=0, stride=1),
            nn.BatchNorm2d(hidden_channels * 2),
            nn.ReLU(),

            nn.ConvTranspose2d(in_channels=hidden_channels * 2, out_channels=out_channels, kernel_size=4, padding=0, stride=1),
            nn.BatchNorm2d(out_channels),
            nn.ReLU(),
        )

    def forward(self, x):
        return self.stacked_layers(x)


class NrPongPixModelV3_128(nn.Module):
    def __init__(self, in_channels=1, hidden_channels=3, out_channels=3):
        super().__init__()
        self.stacked_layers = nn.Sequential(
            nn.ConvTranspose2d(in_channels=in_channels, out_channels=hidden_channels * 4, kernel_size=16, padding=0, stride=1),
            nn.BatchNorm2d(hidden_channels * 4),
            nn.ReLU(),

            nn.ConvTranspose2d(in_channels=hidden_channels * 4, out_channels=hidden_channels * 4, kernel_size=16, padding=0, stride=1),
            nn.BatchNorm2d(hidden_channels * 4),
            nn.ReLU(),

            nn.ConvTranspose2d(in_channels=hidden_channels * 4, out_channels=hidden_channels * 4, kernel_size=32, padding=0, stride=1),
            nn.BatchNorm2d(hidden_channels * 4),
            nn.ReLU(),

            nn.ConvTranspose2d(in_channels=hidden_channels * 4, out_channels=hidden_channels * 4, kernel_size=32, padding=0, stride=1),
            nn.BatchNorm2d(hidden_channels * 4),
            nn.ReLU(),

            nn.ConvTranspose2d(in_channels=hidden_channels * 4, out_channels=hidden_channels * 4, kernel_size=18, padding=0, stride=1),
            nn.BatchNorm2d(hidden_channels * 4),
            nn.ReLU(),

            nn.ConvTranspose2d(in_channels=hidden_channels * 4, out_channels=hidden_channels * 2, kernel_size=13, padding=0, stride=1),
            nn.BatchNorm2d(hidden_channels * 2),
            nn.ReLU(),

            nn.ConvTranspose2d(in_channels=hidden_channels * 2, out_channels=out_channels, kernel_size=4, padding=0, stride=1),
            nn.BatchNorm2d(out_channels),
            nn.Sigmoid(),
        )

    def forward(self, x):
        return self.stacked_layers(x)


# pixynapse models has constant kernel size (4) and bias (False), lets try to use that setup, also different strides and paddings + also feature map size is largest at the start, smallest at the end, also batchnorm is omitted after last conv2dtranspose
class NrPongPixModelV4_64(nn.Module):
    def __init__(self, in_channels=1, hidden_channels=3, out_channels=3):
        super().__init__()
        self.kernel_size = 4

        self.stride_at_start = 1  
        self.stride_nominal = 2

        self.padding_at_start = 0
        self.padding_nominal = 1

        self.stacked_layers = nn.Sequential(
            nn.ConvTranspose2d(in_channels=in_channels, out_channels=hidden_channels * 16, kernel_size=self.kernel_size, padding=self.padding_at_start, stride=self.stride_at_start, bias=False),
            nn.BatchNorm2d(hidden_channels * 16),
            nn.ReLU(),

            nn.ConvTranspose2d(in_channels=hidden_channels * 16, out_channels=hidden_channels * 8, kernel_size=self.kernel_size, padding=self.padding_nominal, stride=self.stride_nominal, bias=False),
            nn.BatchNorm2d(hidden_channels * 8),
            nn.ReLU(),

            nn.ConvTranspose2d(in_channels=hidden_channels * 8, out_channels=hidden_channels * 8, kernel_size=self.kernel_size, padding=self.padding_nominal, stride=self.stride_nominal, bias=False),
            nn.BatchNorm2d(hidden_channels * 8),
            nn.ReLU(),

            nn.ConvTranspose2d(in_channels=hidden_channels *8, out_channels=hidden_channels * 4, kernel_size=self.kernel_size, padding=self.padding_at_start, stride=self.stride_nominal, bias=False),
            nn.BatchNorm2d(hidden_channels * 4),
            nn.ReLU(),

            nn.ConvTranspose2d(in_channels=hidden_channels *4, out_channels=hidden_channels * 4, kernel_size=self.kernel_size, padding=self.padding_at_start, stride=self.stride_at_start, bias=False),
            nn.BatchNorm2d(hidden_channels * 4),
            nn.ReLU(),

            nn.ConvTranspose2d(in_channels=hidden_channels * 4, out_channels=out_channels, kernel_size=self.kernel_size, padding=self.padding_at_start, stride=self.stride_at_start, bias=False),
            nn.Sigmoid(),
        )

    def forward(self, x):
        return self.stacked_layers(x)
    

# similar to NrPongPixModelV4_64 but more fine grained kernels near the end
class NrPongPixModelV5_64(nn.Module):
    def __init__(self, in_channels=1, hidden_channels=3, out_channels=3):
        super().__init__()
        self.kernel_size = 4

        self.stride_at_start = 1  
        self.stride_nominal = 2

        self.padding_at_start = 0
        self.padding_nominal = 1

        self.stacked_layers = nn.Sequential(
            nn.ConvTranspose2d(in_channels=in_channels, out_channels=hidden_channels * 8, kernel_size=self.kernel_size, padding=self.padding_at_start, stride=self.stride_at_start, bias=False),
            nn.BatchNorm2d(hidden_channels * 8),
            nn.ReLU(),

            nn.ConvTranspose2d(in_channels=hidden_channels * 8, out_channels=hidden_channels * 4, kernel_size=self.kernel_size, padding=self.padding_nominal, stride=self.stride_nominal, bias=False),
            nn.BatchNorm2d(hidden_channels * 4),
            nn.ReLU(),

            nn.ConvTranspose2d(in_channels=hidden_channels * 4, out_channels=hidden_channels * 4, kernel_size=self.kernel_size, padding=self.padding_nominal, stride=self.stride_nominal, bias=False),
            nn.BatchNorm2d(hidden_channels * 4),
            nn.ReLU(),

            nn.ConvTranspose2d(in_channels=hidden_channels *4, out_channels=hidden_channels * 4, kernel_size=self.kernel_size, padding=self.padding_at_start, stride=self.stride_nominal, bias=False),
            nn.BatchNorm2d(hidden_channels * 4),
            nn.ReLU(),

            nn.ConvTranspose2d(in_channels=hidden_channels *4, out_channels=hidden_channels * 4, kernel_size=2, padding=self.padding_at_start, stride=self.stride_at_start, bias=False),
            nn.BatchNorm2d(hidden_channels * 4),
            nn.ReLU(),

            nn.ConvTranspose2d(in_channels=hidden_channels *4, out_channels=hidden_channels * 4, kernel_size=2, padding=self.padding_at_start, stride=self.stride_at_start, bias=False),
            nn.BatchNorm2d(hidden_channels * 4),
            nn.ReLU(),

            nn.ConvTranspose2d(in_channels=hidden_channels *4, out_channels=hidden_channels * 4, kernel_size=2, padding=self.padding_at_start, stride=self.stride_at_start, bias=False),
            nn.BatchNorm2d(hidden_channels * 4),
            nn.ReLU(),

            nn.ConvTranspose2d(in_channels=hidden_channels *4, out_channels=hidden_channels * 4, kernel_size=2, padding=self.padding_at_start, stride=self.stride_at_start, bias=False),
            nn.BatchNorm2d(hidden_channels * 4),
            nn.ReLU(),

            nn.ConvTranspose2d(in_channels=hidden_channels *4, out_channels=hidden_channels * 4, kernel_size=2, padding=self.padding_at_start, stride=self.stride_at_start, bias=False),
            nn.BatchNorm2d(hidden_channels * 4),
            nn.ReLU(),

            nn.ConvTranspose2d(in_channels=hidden_channels *4, out_channels=hidden_channels * 4, kernel_size=2, padding=self.padding_at_start, stride=self.stride_at_start, bias=False),
            nn.BatchNorm2d(hidden_channels * 4),
            nn.ReLU(),

            nn.ConvTranspose2d(in_channels=hidden_channels *4, out_channels=hidden_channels * 4, kernel_size=1, padding=self.padding_at_start, stride=self.stride_at_start, bias=False),
            nn.BatchNorm2d(hidden_channels * 4),
            nn.ReLU(),

            nn.ConvTranspose2d(in_channels=hidden_channels * 4, out_channels=out_channels, kernel_size=1, padding=self.padding_at_start, stride=self.stride_at_start, bias=False),
            #nn.Dropout(0.1),

            nn.Sigmoid(),
        )

    def forward(self, x):
        return self.stacked_layers(x)
    
# more fine grained kernels near the end, but 32 output size
class NrPongPixModelV5_32(nn.Module):
    def __init__(self, in_channels=1, hidden_channels=3, out_channels=3):
        super().__init__()
        self.kernel_size = 4

        self.stride_at_start = 1  
        self.stride_nominal = 2

        self.padding_at_start = 0
        self.padding_nominal = 1

        self.stacked_layers = nn.Sequential(
            nn.ConvTranspose2d(in_channels=in_channels, out_channels=hidden_channels * 8, kernel_size=self.kernel_size, padding=self.padding_at_start, stride=self.stride_at_start, bias=False),
            nn.BatchNorm2d(hidden_channels * 8),
            nn.ReLU(),

            nn.ConvTranspose2d(in_channels=hidden_channels * 8, out_channels=hidden_channels * 4, kernel_size=self.kernel_size, padding=self.padding_nominal, stride=self.stride_nominal, bias=False),
            nn.BatchNorm2d(hidden_channels * 4),
            nn.ReLU(),

            nn.ConvTranspose2d(in_channels=hidden_channels * 4, out_channels=hidden_channels * 4, kernel_size=self.kernel_size, padding=self.padding_nominal, stride=self.stride_nominal, bias=False),
            nn.BatchNorm2d(hidden_channels * 4),
            nn.ReLU(),

            nn.ConvTranspose2d(in_channels=hidden_channels *4, out_channels=hidden_channels * 4, kernel_size=self.kernel_size, padding=self.padding_at_start, stride=self.stride_at_start, bias=False),
            nn.BatchNorm2d(hidden_channels * 4),
            nn.ReLU(),

            nn.ConvTranspose2d(in_channels=hidden_channels *4, out_channels=hidden_channels * 4, kernel_size=2, padding=self.padding_at_start, stride=self.stride_at_start, bias=False),
            nn.BatchNorm2d(hidden_channels * 4),
            nn.ReLU(),

            nn.ConvTranspose2d(in_channels=hidden_channels *4, out_channels=hidden_channels * 4, kernel_size=1, padding=self.padding_at_start, stride=self.stride_at_start, bias=False),
            nn.BatchNorm2d(hidden_channels * 4),
            nn.ReLU(),

            nn.ConvTranspose2d(in_channels=hidden_channels * 4, out_channels=out_channels, kernel_size=1, padding=self.padding_at_start, stride=self.stride_at_start, bias=False),
            #nn.Dropout(0.1),

            nn.Sigmoid(),
        )

    def forward(self, x):
        return self.stacked_layers(x)
    
# similar to NrPongPixModelV1, but finer grained kernel sizes near the end
class NrPongPixModelV6_32(nn.Module):
    def __init__(self, in_channels=1, hidden_channels=3, out_channels=3):
        super().__init__()
        self.stacked_layers = nn.Sequential(
            nn.ConvTranspose2d(in_channels=in_channels, out_channels=hidden_channels * 8, kernel_size=16, padding=0, stride=1),
            nn.BatchNorm2d(hidden_channels * 8),
            nn.ReLU(),

            nn.ConvTranspose2d(in_channels=hidden_channels * 8, out_channels=hidden_channels * 8, kernel_size=12, padding=0, stride=1),
            nn.BatchNorm2d(hidden_channels * 8),
            nn.ReLU(),

            nn.ConvTranspose2d(in_channels=hidden_channels * 8, out_channels=hidden_channels * 4, kernel_size=2, padding=0, stride=1),
            nn.BatchNorm2d(hidden_channels * 4),
            nn.ReLU(),

            nn.ConvTranspose2d(in_channels=hidden_channels * 4, out_channels=hidden_channels * 2, kernel_size=2, padding=0, stride=1),
            nn.BatchNorm2d(hidden_channels * 2),
            nn.ReLU(),

            nn.ConvTranspose2d(in_channels=hidden_channels * 2, out_channels=hidden_channels * 2, kernel_size=1, padding=0, stride=1),
            nn.BatchNorm2d(hidden_channels * 2),
            nn.ReLU(),

            nn.ConvTranspose2d(in_channels=hidden_channels * 2, out_channels=out_channels, kernel_size=1, padding=0, stride=1),
            nn.BatchNorm2d(out_channels),
            nn.Sigmoid(),
        )

    def forward(self, x):
        return self.stacked_layers(x)
    

# like NrPongPixModelV6_32, buty with hidden channel distribution similar to NrPongPixModelV1
class NrPongPixModelV7_32(nn.Module):
    def __init__(self, in_channels=1, hidden_channels=3, out_channels=3):
        super().__init__()
        self.stacked_layers = nn.Sequential(
            nn.ConvTranspose2d(in_channels=in_channels, out_channels=hidden_channels * 4, kernel_size=16, padding=0, stride=1),
            nn.BatchNorm2d(hidden_channels * 4),
            nn.ReLU(),

            nn.ConvTranspose2d(in_channels=hidden_channels * 4, out_channels=hidden_channels * 8, kernel_size=12, padding=0, stride=1),
            nn.BatchNorm2d(hidden_channels * 8),
            nn.ReLU(),

            nn.ConvTranspose2d(in_channels=hidden_channels * 8, out_channels=hidden_channels * 8, kernel_size=2, padding=0, stride=1),
            nn.BatchNorm2d(hidden_channels * 8),
            nn.ReLU(),

            nn.ConvTranspose2d(in_channels=hidden_channels * 8, out_channels=hidden_channels * 8, kernel_size=2, padding=0, stride=1),
            nn.BatchNorm2d(hidden_channels * 8),
            nn.ReLU(),

            nn.ConvTranspose2d(in_channels=hidden_channels * 8, out_channels=hidden_channels * 4, kernel_size=1, padding=0, stride=1),
            nn.BatchNorm2d(hidden_channels * 4),
            nn.ReLU(),

            nn.ConvTranspose2d(in_channels=hidden_channels * 4, out_channels=out_channels, kernel_size=1, padding=0, stride=1),
            nn.BatchNorm2d(out_channels),
            nn.Sigmoid(),
        )

    def forward(self, x):
        return self.stacked_layers(x)
    

# similar to V1, but all kernels sizes the same, padding=1, different strides
class NrPongPixModelV8_128_Modular(nn.Module):
    def __init__(self, 
                 in_channels            = 1, 
                 hidden_channels        = 3, 
                 out_channels           = 1, 

                 early_hc_koef          = 4,
                 middle_hc_koef         = 8,
                 late_hc_koef           = 4,

                 n_middle_layers        = 1, 

                 in_kernel_size         = 4, 
                 early_kernel_size      = 4,
                 middle_kernel_size     = 4, 
                 late_kernel_size       = 4,
                 out_kernel_size        = 4,

                 stride_start           = 1,
                 stride_max             = 2,

                 padding                = 1,
                 hidden_activation_cls  = nn.ReLU,
                 dropout_prob           = 0.0
                 ):
        super().__init__()
        self.stacked_layers = nn.Sequential(
            upscaler(in_channels = in_channels,                        out_channels = hidden_channels*early_hc_koef,   kernel_size = in_kernel_size,    stride=stride_max, padding=padding, activation_cls=hidden_activation_cls, dropout_prob=dropout_prob),
            upscaler(in_channels = hidden_channels*early_hc_koef,      out_channels = hidden_channels*middle_hc_koef,  kernel_size = early_kernel_size, stride=stride_max, padding=padding, activation_cls=hidden_activation_cls, dropout_prob=dropout_prob),
          *[upscaler(in_channels = hidden_channels*middle_hc_koef,     out_channels = hidden_channels*middle_hc_koef,  kernel_size = middle_kernel_size,stride=stride_max, padding=padding, activation_cls=hidden_activation_cls, dropout_prob=dropout_prob) for _ in range(n_middle_layers)],
            upscaler(in_channels = hidden_channels*middle_hc_koef,     out_channels = hidden_channels*late_hc_koef,    kernel_size = late_kernel_size,  stride=stride_max, padding=padding, activation_cls=hidden_activation_cls, dropout_prob=dropout_prob),
            upscaler(in_channels = hidden_channels*late_hc_koef,       out_channels = out_channels,                    kernel_size = out_kernel_size,   stride=stride_max, padding=padding, activation_cls=nn.Sigmoid           , dropout_prob=dropout_prob),
        )

    def forward(self, x):
        return self.stacked_layers(x)
    
# similar to V1, but equal sized kernels    
class NrPongPixModelV9_32_Modular(nn.Module):
    def __init__(self, 
                 in_channels            = 1, 
                 hidden_channels        = 3, 
                 out_channels           = 1, 

                 early_hc_koef          = 4,
                 middle_hc_koef         = 8,
                 late_hc_koef           = 4,

                 n_middle_layers        = 2, 

                 in_kernel_size         = 4, 
                 early_kernel_size      = 4,
                 middle_kernel_size     = 4, 
                 late_kernel_size       = 4,
                 out_kernel_size        = 4,

                 stride_start           = 1,
                 stride_max             = 2,

                 hidden_activation_cls  = nn.ReLU,
                 dropout_prob           = 0.0
                 ):
        super().__init__()
        self.stacked_layers = nn.Sequential(
            upscaler(in_channels = in_channels,                        out_channels = hidden_channels*early_hc_koef,   kernel_size = in_kernel_size,    stride=stride_start,    padding=2,  activation_cls=hidden_activation_cls, dropout_prob=dropout_prob),
            upscaler(in_channels = hidden_channels*early_hc_koef,      out_channels = hidden_channels*middle_hc_koef,  kernel_size = early_kernel_size, stride=stride_start,    padding=0,  activation_cls=hidden_activation_cls, dropout_prob=dropout_prob),
          *[upscaler(in_channels = hidden_channels*middle_hc_koef,     out_channels = hidden_channels*middle_hc_koef,  kernel_size = middle_kernel_size,stride=stride_max,      padding=0,  activation_cls=hidden_activation_cls, dropout_prob=dropout_prob) for _ in range(n_middle_layers)],
            upscaler(in_channels = hidden_channels*middle_hc_koef,     out_channels = hidden_channels*late_hc_koef,    kernel_size = late_kernel_size,  stride=stride_start,    padding=0,  activation_cls=hidden_activation_cls, dropout_prob=dropout_prob),
            upscaler(in_channels = hidden_channels*late_hc_koef,       out_channels = out_channels,                    kernel_size = out_kernel_size,   stride=stride_start,    padding=2,  activation_cls=nn.Sigmoid           , dropout_prob=dropout_prob),
        )

    def forward(self, x):
        return self.stacked_layers(x)
    
class NrPongPixModelV9_16_Modular(NrPongPixModelV9_32_Modular):
    def __init__(self, 
                 in_channels            = 1, 
                 hidden_channels        = 3, 
                 out_channels           = 1, 
                 early_hc_koef          = 4, 
                 middle_hc_koef         = 8, 
                 late_hc_koef           = 4, 
                 
                 n_middle_layers        = 1, ## <<-- difference
                 
                 in_kernel_size         = 4, 
                 early_kernel_size      = 4, 
                 middle_kernel_size     = 4, 
                 late_kernel_size       = 4, 
                 out_kernel_size        = 4, 
                 stride_start           = 1, 
                 stride_max             = 2,

                 hidden_activation_cls  = nn.ReLU,
                 dropout_prob           = 0.0
                 ):
        super().__init__(in_channels, hidden_channels, out_channels, early_hc_koef, middle_hc_koef, late_hc_koef, n_middle_layers, in_kernel_size, early_kernel_size, middle_kernel_size, late_kernel_size, out_kernel_size, stride_start, stride_max, hidden_activation_cls=hidden_activation_cls, dropout_prob=dropout_prob)

class NrPongPixModelV9_64_Modular(nn.Module):
    def __init__(self, 
                 in_channels            = 1, 
                 hidden_channels        = 3, 
                 out_channels           = 1, 

                 early_hc_koef          = 4,
                 middle_hc_koef         = 8,
                 late_hc_koef           = 4,

                 n_middle_layers        = 3,  ## <-- difference

                 in_kernel_size         = 4, 
                 early_kernel_size      = 4,
                 middle_kernel_size     = 4, 
                 late_kernel_size       = 4,
                 out_kernel_size        = 4,

                 stride_start           = 1,
                 stride_max             = 2,
                 hidden_activation_cls  = nn.ReLU,
                 dropout_prob           = 0.0
                 ):
        super().__init__()
        self.stacked_layers = nn.Sequential(
            upscaler(in_channels = in_channels,                        out_channels = hidden_channels*early_hc_koef,   kernel_size = in_kernel_size,    stride=stride_start,    padding=2, activation_cls=hidden_activation_cls, dropout_prob=dropout_prob),
            upscaler(in_channels = hidden_channels*early_hc_koef,      out_channels = hidden_channels*middle_hc_koef,  kernel_size = early_kernel_size, stride=stride_start,    padding=0, activation_cls=hidden_activation_cls, dropout_prob=dropout_prob),
          *[upscaler(in_channels = hidden_channels*middle_hc_koef,     out_channels = hidden_channels*middle_hc_koef,  kernel_size = middle_kernel_size,stride=stride_max,      padding=0, activation_cls=hidden_activation_cls, dropout_prob=dropout_prob) for _ in range(n_middle_layers)],
            upscaler(in_channels = hidden_channels*middle_hc_koef,     out_channels = hidden_channels*late_hc_koef,    kernel_size = late_kernel_size,  stride=stride_start,    padding=0, activation_cls=hidden_activation_cls, dropout_prob=dropout_prob),
            upscaler(in_channels = hidden_channels*late_hc_koef,       out_channels = out_channels,                    kernel_size = out_kernel_size,   stride=stride_start,    padding=2, activation_cls=nn.Sigmoid           , dropout_prob=dropout_prob),
        )

    def forward(self, x):
        return self.stacked_layers(x)

# closely replicating architecture from https://docs.pytorch.org/tutorials/beginner/dcgan_faces_tutorial.html#generator
class NrPongPixModelV10_64_Modular(nn.Module):
    def __init__(self, 
                     in_channels            = 1, 
                     hidden_channels        = 64, 
                     out_channels           = 1, 
    
                     early_hc_koef          = 8,
                     middle_hc_koef         = 4,
                     late_hc_koef           = 2,
    
                     n_middle_layers        = 3,
    
                     in_kernel_size         = 4, 
                     early_kernel_size      = 4,
                     middle_kernel_size     = 4, 
                     late_kernel_size       = 4,
                     out_kernel_size        = 2,
    
                     stride_start           = 1,
                     stride_max             = 2,
                     hidden_activation_cls  = nn.ReLU,
                     dropout_prob           = 0.0,
                     last_activation_cls    = nn.Sigmoid, #nn.Tanh,
                     bias                   = False
                     ):
            super().__init__()
            self.stacked_layers = nn.Sequential(
                upscaler(in_channels = in_channels,                     out_channels = hidden_channels*early_hc_koef,   kernel_size = in_kernel_size,   stride=stride_start,  padding=0, activation_cls=hidden_activation_cls, dropout_prob=dropout_prob, bias = bias),
                upscaler(in_channels = hidden_channels*early_hc_koef,   out_channels = hidden_channels*middle_hc_koef,  kernel_size = in_kernel_size,   stride=stride_start,  padding=1, activation_cls=hidden_activation_cls, dropout_prob=dropout_prob, bias = bias), # stride_start is the only difference w.r.t. DCGAN, I had to set it like that to have output res 64pixels
                upscaler(in_channels = hidden_channels*middle_hc_koef,  out_channels = hidden_channels*late_hc_koef,    kernel_size = in_kernel_size,   stride=stride_max,    padding=1, activation_cls=hidden_activation_cls, dropout_prob=dropout_prob, bias = bias),
                upscaler(in_channels = hidden_channels*late_hc_koef,    out_channels = hidden_channels,                 kernel_size = in_kernel_size,   stride=stride_max,    padding=1, activation_cls=hidden_activation_cls, dropout_prob=dropout_prob, bias = bias),
                upscaler(in_channels = hidden_channels*1,               out_channels = out_channels,                    kernel_size = in_kernel_size,   stride=stride_max,    padding=1, activation_cls=last_activation_cls  , dropout_prob=dropout_prob, bias = bias)
            )
    
    def forward(self, x):
        return self.stacked_layers(x)

class NrPongPixModelDCGAN_64_Modular(nn.Module):
    def __init__(self, 
                     in_channels            = 1, 
                     hidden_channels        = 64, 
                     out_channels           = 1, 
    
                     early_hc_koef          = 8,
                     middle_hc_koef         = 4,
                     late_hc_koef           = 2,
    
                     n_middle_layers        = 3,
    
                     in_kernel_size         = 4, 
                     early_kernel_size      = 4,
                     middle_kernel_size     = 4, 
                     late_kernel_size       = 4,
                     out_kernel_size        = 2,
    
                     stride_start           = 1,
                     stride_max             = 2,
                     hidden_activation_cls  = nn.ReLU,
                     dropout_prob           = 0.0,
                     last_activation_cls    = nn.Tanh, #nn.Tanh,
                     bias                   = False
                     ):
            super().__init__()
            self.stacked_layers = nn.Sequential(
                upscaler(in_channels = in_channels,                     out_channels = hidden_channels*early_hc_koef,   kernel_size = in_kernel_size,   stride=stride_start,  padding=0, activation_cls=hidden_activation_cls, dropout_prob=dropout_prob, bias = bias),
                upscaler(in_channels = hidden_channels*early_hc_koef,   out_channels = hidden_channels*middle_hc_koef,  kernel_size = in_kernel_size,   stride=stride_max,    padding=1, activation_cls=hidden_activation_cls, dropout_prob=dropout_prob, bias = bias), # stride_start is the only difference w.r.t. DCGAN, I had to set it like that to have output res 64pixels
                upscaler(in_channels = hidden_channels*middle_hc_koef,  out_channels = hidden_channels*late_hc_koef,    kernel_size = in_kernel_size,   stride=stride_max,    padding=1, activation_cls=hidden_activation_cls, dropout_prob=dropout_prob, bias = bias),
                upscaler(in_channels = hidden_channels*late_hc_koef,    out_channels = hidden_channels,                 kernel_size = in_kernel_size,   stride=stride_max,    padding=1, activation_cls=hidden_activation_cls, dropout_prob=dropout_prob, bias = bias),
                upscaler(in_channels = hidden_channels*1,               out_channels = out_channels,                    kernel_size = in_kernel_size,   stride=stride_max,    padding=1, activation_cls=last_activation_cls  , dropout_prob=dropout_prob, bias = bias, include_batch_norm=False)
            )
    
    def forward(self, x):
        return self.stacked_layers(x)


class PixelShuffler_32(nn.Module):
    def make_upscale(self, in_channels, out_channels, upscale_factor=8, kernel_size=2):
        upscale_result = upscale_factor*upscale_factor
        internal_channels = upscale_result*out_channels

        return nn.Sequential(
            nn.Conv2d(in_channels=in_channels, out_channels=internal_channels, kernel_size=kernel_size, stride=2),
            nn.PixelShuffle(upscale_factor=upscale_factor),        
            nn.BatchNorm2d(out_channels),
            nn.ReLU()
        )

    def __init__(self, 
                 in_channels            = 1, 
                 hidden_channels        = 3, 
                 out_channels           = 1, 

                 early_hc_koef          = 4,
                 middle_hc_koef         = 8,
                 late_hc_koef           = 4,

                 n_middle_layers        = 2, 

                 in_kernel_size         = 4, 
                 early_kernel_size      = 10,
                 middle_kernel_size     = 4, 
                 late_kernel_size       = 8,
                 out_kernel_size        = 4, 

                 hidden_activation_cls  = nn.ReLU,
                 last_activation_cls    = nn.Tanh,
                 dropout_prob           = 0.0
                 ):
        super().__init__()
        self.stacked_layers = nn.Sequential(
            self.make_upscale(in_channels, hidden_channels),
            self.make_upscale(hidden_channels, out_channels),
            nn.Tanh()
        )

    def forward(self, x):
        return self.stacked_layers(x)

class PixelShuffler_64(PixelShuffler_32):
    def __init__(self, 
                    in_channels            = 1, 
                    hidden_channels        = 3, 
                    out_channels           = 1, 

                    early_hc_koef          = 4,
                    middle_hc_koef         = 8,
                    late_hc_koef           = 4,

                    n_middle_layers        = 2, 

                    in_kernel_size         = 4, 
                    early_kernel_size      = 10,
                    middle_kernel_size     = 4, 
                    late_kernel_size       = 8,
                    out_kernel_size        = 4, 

                    hidden_activation_cls  = nn.ReLU,
                    last_activation_cls    = nn.Tanh,
                    dropout_prob           = 0.0
                    ):
        super().__init__()
        self.stacked_layers = nn.Sequential(
            self.make_upscale(in_channels, hidden_channels, upscale_factor=4),
            self.make_upscale(hidden_channels, hidden_channels),            
            self.make_upscale(hidden_channels, hidden_channels),
            nn.Conv2d(in_channels=hidden_channels, out_channels=out_channels, kernel_size=1, stride=1, padding=0),
            nn.Tanh()
        )

    def forward(self, x):
        return self.stacked_layers(x)
