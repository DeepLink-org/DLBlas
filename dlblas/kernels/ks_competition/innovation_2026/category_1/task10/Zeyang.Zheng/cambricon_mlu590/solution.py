import torch
import torch.nn as nn
import torch_mlu
import triton
from triton.runtime import driver
import triton.language as tl


_SIGMOID_DERIVATIVE_LUT = (
    0.25,
    0.24993898,
    0.249756023,
    0.249451488,
    0.249025971,
    0.248480305,
    0.247815549,
    0.24703297,
    0.246134087,
    0.2451206,
    0.243994474,
    0.242757797,
    0.241412908,
    0.239962295,
    0.23840864,
    0.23675479,
    0.23500371,
    0.233158559,
    0.231222555,
    0.229199111,
    0.2270917,
    0.224903896,
    0.222639352,
    0.220301792,
    0.217895001,
    0.215422794,
    0.21288906,
    0.210297674,
    0.207652524,
    0.2049575,
    0.202216491,
    0.199433357,
    0.196611926,
    0.193755999,
    0.190869316,
    0.187955558,
    0.185018346,
    0.18206124,
    0.179087698,
    0.176101118,
    0.173104793,
    0.170101926,
    0.167095631,
    0.164088905,
    0.161084652,
    0.158085644,
    0.155094594,
    0.152114049,
    0.149146453,
    0.14619416,
    0.143259406,
    0.140344277,
    0.137450799,
    0.134580836,
    0.131736159,
    0.128918439,
    0.126129225,
    0.123369962,
    0.120641984,
    0.117946535,
    0.115284748,
    0.112657666,
    0.11006622,
    0.107511275,
    0.104993582,
    0.102513827,
    0.1000726,
    0.0976704136,
    0.0953077078,
    0.0929848477,
    0.0907021239,
    0.0884597674,
    0.086257942,
    0.0840967521,
    0.0819762498,
    0.0798964128,
    0.0778571963,
    0.0758584887,
    0.0739001483,
    0.0719819665,
    0.0701037198,
    0.0682651326,
    0.0664658993,
    0.0647056922,
    0.0629841387,
    0.061300844,
    0.0596553944,
    0.0580473468,
    0.0564762428,
    0.0549416021,
    0.0534429289,
    0.0519797057,
    0.0505514145,
    0.0491575152,
    0.0477974601,
    0.0464706942,
    0.0451766588,
    0.0439147837,
    0.0426844917,
    0.0414852053,
    0.0403163508,
    0.0391773432,
    0.0380676016,
    0.0369865447,
    0.0359335914,
    0.0349081643,
    0.0339096859,
    0.0329375863,
    0.0319912955,
    0.031070251,
    0.0301738922,
    0.0293016657,
    0.0284530241,
    0.0276274253,
    0.0268243346,
    0.0260432232,
    0.0252835732,
    0.0245448668,
    0.0238266028,
    0.0231282804,
    0.0224494096,
    0.0217895117,
    0.0211481098,
    0.0205247421,
    0.0199189484,
    0.0193302836,
    0.0187583081,
    0.0182025898,
    0.0176627059,
    0.0171382446,
    0.0166287981,
    0.0161339734,
    0.0156533793,
    0.0151866348,
    0.0147333723,
    0.0142932255,
    0.0138658416,
    0.0134508722,
    0.0130479783,
    0.0126568312,
    0.0122771049,
    0.0119084856,
    0.0115506658,
    0.0112033449,
    0.0108662294,
    0.0105390353,
    0.0102214813,
    0.00991329923,
    0.00961422175,
    0.00932399277,
    0.00904235989,
    0.00876907911,
    0.00850391202,
    0.0082466267,
    0.00799699593,
    0.00775480084,
    0.00751982676,
    0.00729186554,
    0.00707071414,
    0.00685617514,
    0.00664805667,
    0.00644617202,
    0.00625033909,
    0.00606038189,
    0.0058761281,
    0.00569741102,
    0.00552406767,
    0.0053559402,
    0.00519287586,
    0.00503472518,
    0.00488134287,
    0.00473258784,
    0.00458832411,
    0.00444841804,
    0.00431274017,
    0.00418116525,
    0.00405357173,
    0.0039298404,
    0.00380985695,
    0.00369350915,
    0.0035806885,
    0.00347128999,
    0.00336521096,
    0.00326235197,
    0.00316261686,
    0.00306591205,
    0.00297214626,
    0.00288123125,
    0.0027930818,
    0.00270761433,
    0.00262474827,
    0.00254440517,
    0.00246650935,
    0.00239098654,
    0.00231776549,
    0.00224677636,
    0.00217795209,
    0.00211122725,
    0.00204653805,
    0.00198382302,
    0.00192302233,
    0.00186407822,
    0.00180693413,
    0.00175153569,
    0.00169782992,
    0.0016457655,
    0.00159529236,
    0.00154636241,
    0.00149892876,
    0.00145294575,
    0.0014083694,
    0.00136515684,
    0.00132326677,
    0.00128265866,
    0.00124329363,
    0.00120513386,
    0.00116814254,
    0.00113228406,
    0.00109752384,
    0.00106382847,
    0.00103116559,
    0.00099950342,
    0.000968811568,
    0.00093906041,
    0.000910221192,
    0.000882266089,
    0.000855168095,
    0.000828900957,
    0.000803439354,
    0.000778758666,
    0.000754834968,
    0.000731645152,
    0.00070916675,
    0.000687377993,
    0.000666257809,
    0.000645785709,
    0.000625941844,
    0.000606707064,
    0.000588062569,
    0.000569990429,
    0.000552473066,
    0.000535493484,
    0.000519035209,
    0.000503082236,
    0.000487619109,
    0.00047263084,
    0.000458102848,
    0.000444021018,
    0.0004303717,
    0.000417141622,
    0.000404317892,
    0.000391888083,
    0.000379840116,
    0.000368162291,
    0.0003568432,
    0.0003458719,
    0.000335237681,
    0.00032493021,
    0.000314939447,
    0.0003052557,
    0.000295869511,
    0.000286771799,
    0.000277953659,
    0.000269406533,
    0.000261122099,
    0.000253092294,
    0.00024530926,
    0.000237765489,
    0.000230453588,
    0.000223366442,
    0.000216497152,
    0.00020983904,
    0.0002033856,
    0.000197130546,
    0.000191067797,
    0.000185191428,
    0.000179495735,
    0.000173975161,
    0.000168624305,
    0.000163437988,
    0.000158411116,
    0.000153538815,
    0.000148816325,
    0.000144239049,
    0.00013980252,
    0.000135502414,
    0.000131334542,
    0.000127294828,
    0.000123379345,
    0.000119584278,
    0.000115905903,
    0.000112340655,
    0.000108885055,
    0.000105535721,
    0.000102289392,
    9.91428969e-05,
    9.60931793e-05,
    9.3137256e-05,
    9.02722386e-05,
    8.74953403e-05,
    8.48038471e-05,
    8.21951398e-05,
    7.96666645e-05,
    7.72159547e-05,
    7.48406237e-05,
    7.25383579e-05,
    7.03069018e-05,
    6.81440797e-05,
    6.60477817e-05,
    6.40159633e-05,
    6.20466453e-05,
    6.01378997e-05,
    5.82878674e-05,
    5.64947404e-05,
    5.47567724e-05,
    5.30722609e-05,
    5.14395688e-05,
    4.98570953e-05,
    4.83233016e-05,
    4.68366889e-05,
    4.53958091e-05,
    4.39992473e-05,
    4.264565e-05,
    4.13336893e-05,
    4.00620884e-05,
    3.8829603e-05,
    3.7635029e-05,
    3.64772059e-05,
    3.53550022e-05,
    3.42673156e-05,
    3.32130912e-05,
    3.21912994e-05,
    3.12009361e-05,
    3.02410444e-05,
    2.93106787e-05,
    2.84089365e-05,
    2.75349321e-05,
    2.66878178e-05,
    2.58667624e-05,
    2.50709654e-05,
    2.42996502e-05,
    2.35520638e-05,
    2.28274766e-05,
    2.21251794e-05,
    2.14444881e-05,
    2.07847388e-05,
    2.01452858e-05,
    1.95255034e-05,
    1.89247894e-05,
    1.83425564e-05,
    1.77782349e-05,
    1.72312757e-05,
    1.67011422e-05,
    1.61873195e-05,
    1.56893038e-05,
    1.52066095e-05,
    1.47387645e-05,
    1.42853132e-05,
    1.38458126e-05,
    1.34198335e-05,
    1.30069593e-05,
    1.26067871e-05,
    1.22189267e-05,
    1.18429989e-05,
    1.14786362e-05,
    1.1125484e-05,
    1.07831956e-05,
    1.04514393e-05,
    1.01298883e-05,
    9.81823086e-06,
    9.5161613e-06,
    9.22338495e-06,
    8.93961624e-06,
    8.66457776e-06,
    8.39800123e-06,
    8.13962652e-06,
    7.88920079e-06,
    7.64647848e-06,
    7.41122494e-06,
    7.18320871e-06,
    6.96220786e-06,
    6.74800594e-06,
    6.54039422e-06,
    6.33917034e-06,
    6.14413693e-06,
    5.95510392e-06,
)


@triton.jit
def _head_compute_mix_bwd_transposed_kernel(
    input_mix_ptr,
    mhc_scale_ptr,
    mhc_base_ptr,
    grad_out_ptr,
    sigmoid_derivative_lut_ptr,
    grad_input_mix_ptr,
    grad_mhc_scale_ptr,
    grad_mhc_base_ptr,
):
    rows = tl.arange(0, 2048)
    channels = tl.arange(0, 4)
    offsets = rows[:, None] * 4 + channels[None, :]

    input_mix = tl.load(input_mix_ptr + offsets)
    mhc_scale = tl.load(mhc_scale_ptr)
    mhc_base = tl.load(mhc_base_ptr + channels)[None, :]
    grad_out = tl.load(grad_out_ptr + offsets)

    z = input_mix * mhc_scale + mhc_base
    abs_z = tl.abs(z)
    scaled = tl.minimum(abs_z, 12.0) * 32.0
    index = scaled.to(tl.int32)
    fraction = scaled - index
    lower = tl.load(sigmoid_derivative_lut_ptr + index)
    upper = tl.load(sigmoid_derivative_lut_ptr + index + 1)
    sigmoid_grad = lower + fraction * (upper - lower)
    sigmoid_grad = tl.where(abs_z > 12.0, 0.0, sigmoid_grad)
    grad_z = grad_out * sigmoid_grad
    tl.store(grad_input_mix_ptr + offsets, grad_z * mhc_scale)

    grad_mhc_base = tl.sum(grad_z, axis=0)
    grad_mhc_scale_by_channel = tl.sum(grad_z * input_mix, axis=0)
    grad_mhc_scale = tl.sum(grad_mhc_scale_by_channel, axis=0)
    tl.store(grad_mhc_base_ptr + channels, grad_mhc_base)
    tl.store(grad_mhc_scale_ptr, grad_mhc_scale)


class ModelNew(nn.Module):
    def __init__(self):
        super(ModelNew, self).__init__()
        self._sigmoid_derivative_lut = None
        self._grad_input_mix = None
        self._grad_mhc_scale = None
        self._grad_mhc_base = None
        self._outputs = None
        self._compiled_kernel = None

    def forward(
        self,
        input_mix: torch.Tensor,
        mhc_scale: torch.Tensor,
        mhc_base: torch.Tensor,
        grad_out: torch.Tensor,
    ):
        if self._sigmoid_derivative_lut is None:
            self._sigmoid_derivative_lut = torch.tensor(
                _SIGMOID_DERIVATIVE_LUT,
                dtype=torch.float32,
                device=input_mix.device,
            )

        if self._outputs is None:
            self._grad_input_mix = torch.empty_like(input_mix)
            self._grad_mhc_scale = torch.empty_like(mhc_scale)
            self._grad_mhc_base = torch.empty_like(mhc_base)
            self._outputs = (
                self._grad_input_mix,
                self._grad_mhc_scale,
                self._grad_mhc_base,
            )

        if self._compiled_kernel is None:
            self._compiled_kernel = _head_compute_mix_bwd_transposed_kernel.warmup(
                input_mix,
                mhc_scale,
                mhc_base,
                grad_out,
                self._sigmoid_derivative_lut,
                self._grad_input_mix,
                self._grad_mhc_scale,
                self._grad_mhc_base,
                grid=(1,),
            )
            compiled_kernel = self._compiled_kernel
            run = compiled_kernel.run
            function = compiled_kernel.function
            packed_metadata = compiled_kernel.packed_metadata
            device = driver.active.get_current_device()
            stream = driver.active.get_current_stream(device)
            sigmoid_derivative_lut_tensor = self._sigmoid_derivative_lut
            sigmoid_derivative_lut_address = (
                sigmoid_derivative_lut_tensor.data_ptr()
            )
            grad_input_output_tensor = self._grad_input_mix
            grad_input_output_address = self._grad_input_mix.data_ptr()
            grad_scale_output_tensor = self._grad_mhc_scale
            grad_scale_output_address = grad_scale_output_tensor.data_ptr()
            grad_base_output_tensor = self._grad_mhc_base
            grad_base_output_address = grad_base_output_tensor.data_ptr()
            input_mix_address = input_mix.data_ptr()
            mhc_scale_address = mhc_scale.data_ptr()
            mhc_base_address = mhc_base.data_ptr()
            grad_out_address = grad_out.data_ptr()
            output_tuple = self._outputs

            def forward_compiled(
                current_input_mix,
                current_mhc_scale,
                current_mhc_base,
                current_grad_out,
            ):
                nonlocal input_mix, input_mix_address
                nonlocal mhc_scale, mhc_scale_address
                nonlocal mhc_base, mhc_base_address
                nonlocal grad_out, grad_out_address
                if current_input_mix is not input_mix:
                    input_mix = current_input_mix
                    input_mix_address = input_mix.data_ptr()
                if current_mhc_scale is not mhc_scale:
                    mhc_scale = current_mhc_scale
                    mhc_scale_address = mhc_scale.data_ptr()
                if current_mhc_base is not mhc_base:
                    mhc_base = current_mhc_base
                    mhc_base_address = mhc_base.data_ptr()
                if current_grad_out is not grad_out:
                    grad_out = current_grad_out
                    grad_out_address = grad_out.data_ptr()
                run(
                    1,
                    1,
                    1,
                    stream,
                    function,
                    packed_metadata,
                    None,
                    None,
                    None,
                    input_mix_address,
                    mhc_scale_address,
                    mhc_base_address,
                    grad_out_address,
                    sigmoid_derivative_lut_address,
                    grad_input_output_address,
                    grad_scale_output_address,
                    grad_base_output_address,
                )
                return output_tuple

            self._forward_compiled = forward_compiled
            self.forward = forward_compiled

        return self._forward_compiled(
            input_mix,
            mhc_scale,
            mhc_base,
            grad_out,
        )


batch0 = 2
batch1 = 1024
mhc_mult = 4


def get_inputs():
    input_mix = torch.randn(batch0, batch1, mhc_mult, dtype=torch.float32)
    mhc_scale = torch.randn(1, dtype=torch.float32)
    mhc_base = torch.randn(mhc_mult, dtype=torch.float32)
    grad_out = torch.randn(batch0, batch1, mhc_mult, dtype=torch.float32)

    return [input_mix, mhc_scale, mhc_base, grad_out]


def get_init_inputs():
    return []
