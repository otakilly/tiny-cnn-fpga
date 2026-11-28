# tiny-cnn-fpga

running a small quantized cnn on a real fpga board (de10-lite) and showing its predictions on the 7-segment displays

pure python + numpy for the network, verilog for the circuit, quartus for the board. no ml framework, no hls

![DE10-Lite running CNN inference on image 16 (9 -> 9)](img/de10_correct_16_9-9.jpg)

![Single-digit integer logits for MNIST image 16](img/fig_single_digit_16.png)

---

After building a CNN from scratch in NumPy, I wanted to see what actually happens between a trained model and a real circuit. So I shrunk it with filter pruning and int8 quantization, rewrote its inference using integers only (because an fpga has no floating point unit), and put it on a DE10-Lite board.

## what it does

the network is as small as it gets:

28x28 image -> conv 3x3 (6 filters) -> relu -> maxpool 2x2 -> dense 10 -> argmax

no padding, one conv layer, nothing fancy.

on the python side (cnn_fpga.py), it trains an 8-filter float32 network on MNIST, prunes 2 filters, fine-tunes for one epoch, quantizes everything to integers (int8 weights, int32 biases, uint8 activations), and exports all the weights and test images as .mem files.

on the fpga side (DE10-Lite, Intel MAX 10):

- 50 real MNIST test images are stored inside the board's on-chip memory (M9K BRAM)
- the top button (KEY0) cycles through the images (00 to 49) and shows the image index and its true label on the 7-segment displays (00  7--)
- the bottom button (KEY1) runs the CNN inference (~1.2 ms at 50 MHz) and replaces the last dash with the predicted digit (00  7-7)
- LEDR0 lights up when the prediction is right, LEDR1 when it's wrong (for example image 08 is a 5 that the model predicts as 6, matching the python model bit for bit)

## how it works (roughly)

**compression.** I removed 2 whole filters (the ones with the smallest L1 norm) instead of single weights, because zeroed weights don't make a simple circuit any smaller. One epoch of fine-tuning afterwards gets the accuracy back. Then each weight tensor gets one scale s = max|w| / 127 so weights fit in int8. Overall: **5.30x less memory** (54.4 KB down to 10.3 KB) for **96.62 %** test accuracy on MNIST.

**integer inference.** this is the part that took the longest. the circuit only does integer additions, multiplications and bit shifts:

- pixels are uint8 (0..255), weights are int8, accumulators are int32
- biases have to be int32 in the scale of the accumulator, putting them in int8 like the weights is wrong
- between conv and maxpool, multiplying by a real scale factor becomes (acc * M1 + 2^(n1-1)) >> n1 (with M1 = 26462, n1 = 23), then clipped to 0..255
- no softmax at inference, just an argmax on the 10 int32 logits

**the circuit.** it's intentionally simple: a single sequential multiply-accumulate (MAC) unit driven by a state machine. It takes **58 822 cycles per image** (~1.18 ms at 50 MHz). The requantization step is split into two clock cycles (cnn_core.v) so the 32x32 multiplication doesn't bottleneck the clock.

## results

python compression chain (10 000 MNIST test images):

| model | test accuracy | parameters | memory | compression |
|---|---:|---:|---:|---:|
| float32 (F=8) | 96.26 % | 13 610 | 54.4 KB | 1.00x |
| pruned (float32, F=6) | 90.03 % | 10 210 | 40.8 KB | 1.33x |
| pruned + fine-tuned + int8 weights | 96.63 % | 10 210 | 10.3 KB | 5.30x |
| **pure integer (FPGA)** | **96.62 %** | **10 210** | **10.3 KB** | **5.30x** |

on the DE10-Lite (Intel MAX 10, Quartus Prime Lite 19.1):

- **logic elements:** 1 978 / 49 760 (4 %)
- **on-chip memory (M9K):** 158 kbit / 1 677 kbit (9 %)
- **DSP multipliers:** 6 / 288 (2 %)
- **latency:** 58 822 cycles (**~1.18 ms / image** at 50 MHz, max clock ~65 MHz)

## things i learned doing this

- **verilog in practice:** I practiced the basics on HDLBits before starting, but building a full project with memory timing, state machines and a real board was much harder. I had to dig around a lot, watch YouTube videos and look at how other people structured similar projects for inspiration
- a quantized network isn't just int8 weights: the activations, the int32 biases and the fixed-point rescaling between layers are where all the actual work is
- in verilog, one unsigned operand silently turns a whole expression unsigned, so a pixel has to be cast to signed before multiplying by a signed weight
- on-chip block rams (M9K) take one cycle to answer, so the state machine needs a drain cycle at the end of each loop
- on MAX 10, if you don't enable memory initialization (Single Image with ERAM in Quartus), the weight and image ROMs get synthesized as ~13 000 LUTs instead of M9K blocks. Enabling it dropped logic usage from 13 410 LEs down to 1 978 LEs
- external buttons arrive at random times relative to the 50 MHz clock, so they go through 2 flip-flops to avoid metastability before edge detection
- seeing the board make the exact same mistake as the python model on image 08 (predicting 6 for a 5) was the best sanity check that it's really computing the network

## todo maybe

- parallel version: 6 MACs in parallel for the conv layer + 10 for the dense layer
- line buffer + sliding 3x3 window so each pixel is only read once
- stream live images from the PC over UART if I get a 3.3 V USB-serial adapter
- try per-filter quantization scales or quantization-aware training
