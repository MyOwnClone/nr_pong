import torch
from torch import nn as nn
from torch.nn import functional as F

from phys.phys_data import FeatureIdx

class NrPongPhysLSTMLin(nn.Module):
    def __init__(self, input_size, hidden_size, num_layers, out_features=1, dropout=0.0):
        super().__init__()
        self.lstm   = nn.LSTM(input_size=input_size, hidden_size=hidden_size, batch_first=True, dropout=dropout, num_layers=num_layers, bias=True)
        self.linear = nn.Linear(in_features=hidden_size, out_features=out_features)

    def forward(self, x):
        out, (h_n, c_n) = self.lstm(x)
        out = F.tanh(out)
        out = self.linear(out[:, -1]) # out contains per timestep outputs, [-1] takes output for final timestep
        # docs say out is "containing the output features (h_t) from the last layer of the LSTM, for each t." and we take [-1] so for last T
        return out


class NrPongPhysLSTMLinSigmoid(nn.Module):
    def __init__(self, input_size, hidden_size, num_layers, out_features=1, dropout=0.0):
        super().__init__()
        self.lstm   = nn.LSTM(input_size=input_size, hidden_size=hidden_size, batch_first=True, dropout=dropout, num_layers=num_layers, bias=True)
        self.linear = nn.Linear(in_features=hidden_size, out_features=out_features)

    def forward(self, x):
        out, (h_n, c_n) = self.lstm(x)
        out = F.tanh(out)
        out = self.linear(out[:, -1])
        out = F.sigmoid(out)
        return out


class NrPongPhysLSTMLin2(nn.Module):
    def __init__(self, input_size, hidden_size, num_layers, out_features=1, dropout=0.0):
        super().__init__()
        self.lstm   = nn.LSTM(input_size=input_size, hidden_size=hidden_size, batch_first=True, dropout=dropout, num_layers=num_layers, bias=True)
        self.linear1 = nn.Linear(in_features=hidden_size, out_features=hidden_size)
        self.dropout = nn.Dropout(p=dropout)
        self.linear2 = nn.Linear(in_features=hidden_size, out_features=out_features)

    def forward(self, x):
        out, (h_n, c_n) = self.lstm(x)
        out = F.tanh(out)
        out = self.linear1(out[:, -1])
        out = F.tanh(out)
        out = self.dropout(out)
        out = self.linear2(out)
        return out


class NrPongPhysLSTMLinLN(nn.Module):
    def __init__(self, input_size, hidden_size, num_layers, out_features=1, dropout=0.0):
        super().__init__()
        self.lstm   = nn.LSTM(input_size=input_size, hidden_size=hidden_size, batch_first=True, dropout=dropout, num_layers=num_layers, bias=True)
        self.linear = nn.Linear(in_features=hidden_size, out_features=out_features)
        self.layer_norm = nn.LayerNorm(hidden_size)

    def forward(self, x):
        out, (h_n, c_n) = self.lstm(x)
        out = self.layer_norm(out)
        out = F.tanh(out)
        out = self.linear(out[:, -1])
        return out


class NrPongPhysLSTMLinBN(nn.Module):
    def __init__(self, input_size, hidden_size, num_layers, out_features=1, separation_length=6, dropout=0.0):
        super().__init__()
        self.lstm   = nn.LSTM(input_size=input_size, hidden_size=hidden_size, batch_first=True, dropout=dropout, num_layers=num_layers, bias=True)
        self.linear = nn.Linear(in_features=hidden_size, out_features=out_features)
        self.bn = nn.BatchNorm1d(separation_length)

    def forward(self, x):
        out, (h_n, c_n) = self.lstm(x)
        out = self.bn(out)
        out = F.tanh(out)
        out = self.linear(out[:, -1])
        return out


class NrPongPhysLSTMLinBNNoAct(nn.Module):
    def __init__(self, input_size, hidden_size, num_layers, out_features=1, separation_length=6, dropout=0.0):
        super().__init__()
        self.lstm   = nn.LSTM(input_size=input_size, hidden_size=hidden_size, batch_first=True, dropout=dropout, num_layers=num_layers, bias=True)
        self.linear = nn.Linear(in_features=hidden_size, out_features=out_features)
        self.bn = nn.BatchNorm1d(separation_length)

    def forward(self, x):
        out, (h_n, c_n) = self.lstm(x)
        out = self.bn(out)
        out = self.linear(out[:, -1])
        return out


class AttentionLayer(nn.Module):
    def __init__(self, hidden_size, dropout=0.0):
        super().__init__()
        self.attention = nn.Linear(hidden_size, 1)
        self.hidden_size = hidden_size
        self.dropout = nn.Dropout(p=dropout)

    def forward(self, lstm_output):
        # assuming lstm_output has shape: batch, seq_len, hidden_size
        # TODO: debug this to see how dimensions are handled
        scores = self.attention(lstm_output)
        scores = self.dropout(scores)
        weights = torch.softmax(scores, dim=1) # make all values sum up to 1 so they are usable as weights
        context = torch.sum(weights * lstm_output, dim=1) # each distinct hidden state timestep from lstm_out is now multiplied by the weight, so result is effectively a weighted sum
        return context


class NrPongPhysLSTMLinBNAttn(nn.Module):
    def __init__(self, input_size, hidden_size, num_layers, out_features=1, separation_length=6, dropout=0.0):
        super().__init__()
        self.lstm   = nn.LSTM(input_size=input_size, hidden_size=hidden_size, batch_first=True, dropout=dropout, num_layers=num_layers, bias=True)
        self.linear = nn.Linear(in_features=hidden_size, out_features=out_features)
        self.bn = nn.BatchNorm1d(separation_length)
        self.attn = AttentionLayer(hidden_size) # inspired by https://www.datacamp.com/tutorial/lstm-models?dc_referrer=https%3A%2F%2Fduckduckgo.com%2F

    def forward(self, x):
        out, (h_n, c_n) = self.lstm(x) # output shape: 560 (bs), 10 (sequence length), 128 (hidden dim)
        out = self.bn(out)
        out = self.attn(out) # resulting values are 0-1 weighted based on learned attention, shape is 560 (batch size), 128 (hidden dim), so attn effectively squashes all the sequences to just 128 vector, weighted by the attn
        out = F.tanh(out)
        out = self.linear(out)
        return out


class NrPongPhysLSTMLinBNBidir(nn.Module):
    def __init__(self, input_size, hidden_size, num_layers, out_features=1, separation_length=6, use_clamp_and_round = False, dropout=0.0):
        super().__init__()
        self.lstm   = nn.LSTM(input_size=input_size, hidden_size=hidden_size, batch_first=True, dropout=dropout, num_layers=num_layers, bias=True, bidirectional=True)
        self.linear = nn.Linear(in_features=hidden_size*2, out_features=out_features)
        self.bn = nn.BatchNorm1d(separation_length)
        self.use_clamp_and_round = use_clamp_and_round

    def forward(self, x):
        out, (h_n, c_n) = self.lstm(x)
        out = self.bn(out)
        out = F.tanh(out)
        out = self.linear(out[:, -1])

        if self.use_clamp_and_round:
            # ball x
            out[:,FeatureIdx.BALL_X] = torch.clamp(out[:,FeatureIdx.BALL_X].clone(), 0, 1)
            # ball y
            out[:,FeatureIdx.BALL_Y] = torch.clamp(out[:,FeatureIdx.BALL_Y].clone(), 0, 1)

            # bounced_01
            out[:,FeatureIdx.BOUNCED_01] = torch.clamp(out[:,FeatureIdx.BOUNCED_01].clone(), 0, 1)
            out[:,FeatureIdx.BOUNCED_01] = torch.round(out[:,FeatureIdx.BOUNCED_01]) 

            # dir x
            out[:,FeatureIdx.DIR_X] = torch.clamp(out[:,FeatureIdx.DIR_X].clone(), 0, 1)
            out[:,FeatureIdx.DIR_X] = torch.round(out[:,FeatureIdx.DIR_X])

            # dir y
            out[:,FeatureIdx.DIR_Y] = torch.clamp(out[:,FeatureIdx.DIR_Y].clone(), 0, 1)
            out[:,FeatureIdx.DIR_Y] = torch.round(out[:,FeatureIdx.DIR_Y]) 
        return out


class NrPongPhysLSTMLinBNBidirMoreTanh(nn.Module):
    def __init__(self, input_size, hidden_size, num_layers, out_features=1, separation_length=6, dropout=0.0):
        super().__init__()
        self.lstm   = nn.LSTM(input_size=input_size, hidden_size=hidden_size, batch_first=True, dropout=dropout, num_layers=num_layers, bias=True, bidirectional=True)
        self.linear = nn.Linear(in_features=hidden_size*2, out_features=out_features)
        self.bn = nn.BatchNorm1d(separation_length)

    def forward(self, x):
        out, (h_n, c_n) = self.lstm(x)
        out = self.bn(out)
        out = F.tanh(out)
        out = self.linear(out[:, -1])
        out = F.tanh(out)
        return out


class NrPongPhysLSTMLinBNBidirAttnMoreTanh(nn.Module):
    def __init__(self, input_size, hidden_size, num_layers, out_features=1, separation_length=6, dropout=0.0):
        super().__init__()
        self.lstm   = nn.LSTM(input_size=input_size, hidden_size=hidden_size, batch_first=True, dropout=dropout, num_layers=num_layers, bias=True, bidirectional=True)
        self.linear = nn.Linear(in_features=hidden_size*2, out_features=out_features)
        self.bn = nn.BatchNorm1d(separation_length)
        self.attn = AttentionLayer(hidden_size*2) # inspired by https://www.datacamp.com/tutorial/lstm-models?dc_referrer=https%3A%2F%2Fduckduckgo.com%2F
        self.dropout = nn.Dropout(p=dropout)

    def forward(self, x):
        out, (h_n, c_n) = self.lstm(x) # output shape: 560 (bs), 10 (sequence length), 128 (hidden dim)
        out = self.bn(out)
        out = F.tanh(out)
        out = self.attn(out) # resulting values are 0-1 weighted based on learned attention, shape is 560 (batch size), 128 (hidden dim), so attn effectively squashes all the sequences to just 128 vector, weighted by the attn
        out = F.tanh(out)
        out = self.dropout(out)
        out = self.linear(out)
        out = F.tanh(out)
        return out


class NrPongPhysLSTMLinBNBidirAttn(nn.Module):
    def __init__(self, input_size, hidden_size, num_layers, out_features=1, separation_length=6, dropout=0.0):
        super().__init__()
        self.lstm   = nn.LSTM(input_size=input_size, hidden_size=hidden_size, batch_first=True, dropout=dropout, num_layers=num_layers, bias=True, bidirectional=True)
        self.linear = nn.Linear(in_features=hidden_size*2, out_features=out_features)
        self.bn = nn.BatchNorm1d(separation_length)
        self.attn = AttentionLayer(hidden_size*2) # inspired by https://www.datacamp.com/tutorial/lstm-models?dc_referrer=https%3A%2F%2Fduckduckgo.com%2F

    def forward(self, x):
        out, (h_n, c_n) = self.lstm(x) # output shape: 560 (bs), 10 (sequence length), 128 (hidden dim)
        out = self.bn(out)
        out = self.attn(out) # resulting values are 0-1 weighted based on learned attention, shape is 560 (batch size), 128 (hidden dim), so attn effectively squashes all the sequences to just 128 vector, weighted by the attn
        out = F.tanh(out)
        out = self.linear(out)
        return out


class NrPongPhysLSTMLinBNSigmoid(nn.Module):
    def __init__(self, input_size, hidden_size, num_layers, out_features=1, separation_length=6, dropout=0.0):
        super().__init__()
        self.lstm   = nn.LSTM(input_size=input_size, hidden_size=hidden_size, batch_first=True, dropout=dropout, num_layers=num_layers, bias=True)
        self.linear = nn.Linear(in_features=hidden_size, out_features=out_features)
        self.bn = nn.BatchNorm1d(separation_length)


    def forward(self, x):
        out, (h_n, c_n) = self.lstm(x)
        out = self.bn(out)
        out = F.tanh(out)
        out = self.linear(out[:, -1])
        out = F.sigmoid(out)
        out = self.dropout(out)
        return out


class NrPongPhysLSTMLinRMS(nn.Module):
    def __init__(self, input_size, hidden_size, num_layers, out_features=1, dropout=0.0):
        super().__init__()
        self.lstm   = nn.LSTM(input_size=input_size, hidden_size=hidden_size, batch_first=True, dropout=dropout, num_layers=num_layers, bias=True)
        self.linear = nn.Linear(in_features=hidden_size, out_features=out_features)
        self.norm = nn.RMSNorm(hidden_size)

    def forward(self, x):
        out, (h_n, c_n) = self.lstm(x)
        out = self.norm(out)
        out = F.tanh(out)
        out = self.linear(out[:, -1])
        return out


class NrPongPhysLSTMLinInitialTrainable(nn.Module):
    def __init__(self, input_size, hidden_size, num_layers, out_features=1, batch_size=1, dropout=0.0):
        super().__init__()
        self.lstm   = nn.LSTM(input_size=input_size, hidden_size=hidden_size, batch_first=True, dropout=dropout, num_layers=num_layers, bias=True)
        self.linear = nn.Linear(in_features=hidden_size, out_features=out_features)

        self.h0 = nn.Parameter(torch.zeros(num_layers, 1, hidden_size), requires_grad=True)
        self.c0 = nn.Parameter(torch.zeros(num_layers, 1, hidden_size), requires_grad=True)

    def forward(self, x):
        B, T, C = x.shape
        real_h0 = self.h0.repeat(1, B, 1)
        real_c0 = self.h0.repeat(1, B, 1)
        out, (h_n, c_n) = self.lstm(x, (real_h0, real_c0))
        out = F.tanh(out)
        out = self.linear(out[:, -1])
        return out


class NrPongPhysLSTMProj(nn.Module):
    def __init__(self, input_size, hidden_size, num_layers, out_features=1, dropout=0.0):
        super().__init__()
        self.lstm   = nn.LSTM(input_size=input_size, hidden_size=hidden_size, batch_first=True, dropout=dropout, num_layers=num_layers, bias=True, proj_size=out_features)

    def forward(self, x):
        # note that i had to skip the torch.round() on the out[0][2] (bounced_01) because i was getting RuntimeError: one of the variables needed for gradient computation has been modified by an inplace operation:
        # see:
        #  https://discuss.pytorch.org/t/torch-round-gradient/28628
        #  https://discuss.pytorch.org/t/gradient-computation-modified-by-an-inplace-operation/191242

        out, (h_n, c_n) = self.lstm(x)
        out = F.tanh(out)
        out = out[:, -1]
        return out


class NrPongPhysLSTMProjLN(nn.Module):
    def __init__(self, input_size, hidden_size, num_layers, out_features=1, dropout=0.0):
        super().__init__()
        self.lstm   = nn.LSTM(input_size=input_size, hidden_size=hidden_size, batch_first=True, dropout=dropout, num_layers=num_layers, bias=True, proj_size=out_features)
        self.layer_norm = nn.LayerNorm(out_features)

    def forward(self, x):
        # note that i had to skip the torch.round() on the out[0][2] (bounced_01) because i was getting RuntimeError: one of the variables needed for gradient computation has been modified by an inplace operation:
        # see:
        #  https://discuss.pytorch.org/t/torch-round-gradient/28628
        #  https://discuss.pytorch.org/t/gradient-computation-modified-by-an-inplace-operation/191242

        out, (h_n, c_n) = self.lstm(x)
        out = self.layer_norm(out)
        out = F.tanh(out)
        out = out[:, -1]
        return out


class NrPongPhysLSTMProjLinLN(nn.Module):
    def __init__(self, input_size, hidden_size, num_layers, out_features=1, dropout=0.0):
        super().__init__()
        # proj needs to be < hidden_size
        self.lstm   = nn.LSTM(input_size=input_size, hidden_size=hidden_size, batch_first=True, dropout=dropout, num_layers=num_layers, bias=True, proj_size=hidden_size//2)
        self.layer_norm = nn.LayerNorm(hidden_size//2)
        self.linear = nn.Linear(in_features=hidden_size//2, out_features=out_features)

    def forward(self, x):
        # note that i had to skip the torch.round() on the out[0][2] (bounced_01) because i was getting RuntimeError: one of the variables needed for gradient computation has been modified by an inplace operation:
        # see:
        #  https://discuss.pytorch.org/t/torch-round-gradient/28628
        #  https://discuss.pytorch.org/t/gradient-computation-modified-by-an-inplace-operation/191242

        out, (h_n, c_n) = self.lstm(x)
        out = self.layer_norm(out)
        out = F.tanh(out)
        out = self.linear(out[:, -1])
        return out


class NrPongPhysLSTMProjLinLN2(nn.Module):
    def __init__(self, input_size, hidden_size, num_layers, out_features=1, dropout=0.0):
        super().__init__()
        # proj needs to be < hidden_size
        self.lstm   = nn.LSTM(input_size=input_size, hidden_size=hidden_size, batch_first=True, dropout=dropout, num_layers=num_layers, bias=True, proj_size=hidden_size//2)
        self.layer_norm1 = nn.LayerNorm(hidden_size//2)
        self.linear = nn.Linear(in_features=hidden_size//2, out_features=out_features)
        self.layer_norm2 = nn.LayerNorm(out_features)
        self.dropout = nn.Dropout(p=dropout)

    def forward(self, x):
        # note that i had to skip the torch.round() on the out[0][2] (bounced_01) because i was getting RuntimeError: one of the variables needed for gradient computation has been modified by an inplace operation:
        # see:
        #  https://discuss.pytorch.org/t/torch-round-gradient/28628
        #  https://discuss.pytorch.org/t/gradient-computation-modified-by-an-inplace-operation/191242

        out, (h_n, c_n) = self.lstm(x)
        out = self.layer_norm1(out)
        out = F.tanh(out)
        out = self.linear(out[:, -1])
        out = self.dropout(out)
        out = self.layer_norm2(out)
        return out


class NrPongPhysLSTMPure(nn.Module):
    def __init__(self, input_size, hidden_size, num_layers, out_features=1, dropout=0.0):
        super().__init__()
        self.lstm   = nn.LSTM(input_size=input_size, hidden_size=out_features, batch_first=True, dropout=dropout, num_layers=num_layers, bias=True)

    def forward(self, x):
        # note that i had to skip the torch.round() on the out[0][2] (bounced_01) because i was getting RuntimeError: one of the variables needed for gradient computation has been modified by an inplace operation:
        # see:
        #  https://discuss.pytorch.org/t/torch-round-gradient/28628
        #  https://discuss.pytorch.org/t/gradient-computation-modified-by-an-inplace-operation/191242

        out, (h_n, c_n) = self.lstm(x)
        out = F.tanh(out)
        out = out[:, -1]
        return out


class NrPongPhysGRU(nn.Module):
    def __init__(self, input_size, hidden_size, num_layers, out_features=1, dropout=0.0):
        super().__init__()
        self.gru    = nn.GRU(input_size=input_size, hidden_size=hidden_size, batch_first=True, dropout=dropout, num_layers=num_layers, bias=True)
        self.linear = nn.Linear(in_features=hidden_size, out_features=out_features)

    def forward(self, x):
        out,_ = self.gru(x)
        out = F.tanh(out)
        out = self.linear(out[:, -1])
        #out[:,2] = torch.round(out[:,2]) # bounced_01
        return out


class NrPongPhysRNN(nn.Module):
    def __init__(self, input_size, hidden_size, num_layers, out_features=1, dropout=0.0):
        super().__init__()
        self.rnn    = nn.RNN(input_size=input_size, hidden_size=hidden_size, batch_first=True, dropout=dropout, num_layers=num_layers, bias=True)
        self.linear = nn.Linear(in_features=hidden_size, out_features=out_features)

    def forward(self, x):
        out,_ = self.rnn(x)
        out = F.tanh(out)
        out = self.linear(out[:, -1])        
        #out[:,2] = torch.round(out[:,2]) # bounced_01
        return out
