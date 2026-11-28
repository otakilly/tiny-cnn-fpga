import os
import time
import numpy as np
import pandas as pd

SEED = 0
S_X = 1.0 / 255.0   # uint8 pixel * S_X = float input in [0, 1]


def load_data():
    train = pd.read_csv("mnist_train.csv").values
    test = pd.read_csv("mnist_test.csv").values

    Y_train = train[:, 0].astype(int)
    Y_test = test[:, 0].astype(int)
    X_train = (train[:, 1:].astype(np.float32) / 255.0).reshape(-1, 28, 28)
    X_test = (test[:, 1:].astype(np.float32) / 255.0).reshape(-1, 28, 28)
    return X_train, Y_train, X_test, Y_test


def to_uint8(X):
    return np.rint(X * 255.0).astype(np.uint8)


def one_hot(Y):
    return np.eye(10, dtype=np.float32)[Y]


def batches(X, Y, batch_size):
    idx = np.random.permutation(len(X))
    for i in range(0, len(X), batch_size):
        b = idx[i:i + batch_size]
        yield X[b], Y[b]


def init_params(F=8):
    # He init
    W1 = (np.random.randn(F, 3, 3) * np.sqrt(2.0 / 9.0)).astype(np.float32)
    b1 = np.zeros(F, dtype=np.float32)
    W2 = (np.random.randn(F * 13 * 13, 10) * np.sqrt(2.0 / (F * 13 * 13))).astype(np.float32)
    b2 = np.zeros(10, dtype=np.float32)
    return {"W1": W1, "b1": b1, "W2": W2, "b2": b2}


def conv_fwd(X, W, b):
    # 28x28 -> 26x26, no padding (im2col style)
    N, H, W_in = X.shape
    F, kh, kw = W.shape
    Ho, Wo = H - kh + 1, W_in - kw + 1

    patches = np.zeros((N, Ho, Wo, kh, kw), dtype=np.float32)
    for u in range(kh):
        for v in range(kw):
            patches[:, :, :, u, v] = X[:, u:u + Ho, v:v + Wo]

    patches_col = patches.reshape(N * Ho * Wo, kh * kw)
    W_col = W.reshape(F, kh * kw)
    Z = (patches_col @ W_col.T + b.reshape(1, F)).reshape(N, Ho, Wo, F).transpose(0, 3, 1, 2)
    return Z, patches_col


def conv_bwd(dZ, patches_col):
    N, F, Ho, Wo = dZ.shape
    db = np.sum(dZ, axis=(0, 2, 3))
    dZ_col = dZ.transpose(0, 2, 3, 1).reshape(N * Ho * Wo, F)
    dW = (dZ_col.T @ patches_col).reshape(F, 3, 3)
    return dW, db


def relu(Z):
    return np.maximum(0, Z)


def maxpool_fwd(A):
    B, F, H, W = A.shape
    return A.reshape(B, F, H // 2, 2, W // 2, 2).max(axis=(3, 5))


def maxpool_bwd(dP, A, P):
    B, F, H, W = A.shape
    blocks = A.reshape(B, F, H // 2, 2, W // 2, 2)
    mask = blocks == P.reshape(B, F, H // 2, 1, W // 2, 1)
    return (mask * dP.reshape(B, F, H // 2, 1, W // 2, 1)).reshape(B, F, H, W)


def softmax(Z):
    e = np.exp(Z - np.max(Z, axis=1, keepdims=True))
    return e / np.sum(e, axis=1, keepdims=True)


def loss_fn(A2, Y):
    return float(-np.mean(np.log(A2[np.arange(len(Y)), Y] + 1e-12)))


def forward(X, params):
    Z1, patches_col = conv_fwd(X, params["W1"], params["b1"])
    A1 = relu(Z1)
    P = maxpool_fwd(A1)
    Pf = P.reshape(X.shape[0], -1)
    Z2 = Pf @ params["W2"] + params["b2"]
    A2 = softmax(Z2)
    cache = {"patches_col": patches_col, "Z1": Z1, "A1": A1, "P": P, "Pf": Pf, "Z2": Z2, "A2": A2}
    return A2, cache


def backward(cache, Y, params):
    dZ2 = (cache["A2"] - one_hot(Y)) / len(Y)
    dW2 = cache["Pf"].T @ dZ2
    db2 = np.sum(dZ2, axis=0)
    dPf = dZ2 @ params["W2"].T

    dP = dPf.reshape(cache["P"].shape)
    dA1 = maxpool_bwd(dP, cache["A1"], cache["P"])
    dZ1 = dA1 * (cache["Z1"] > 0)
    dW1, db1 = conv_bwd(dZ1, cache["patches_col"])
    return {"W1": dW1, "b1": db1, "W2": dW2, "b2": db2}


def predict(X, params):
    preds = []
    for i in range(0, len(X), 1000):
        _, cache = forward(X[i:i + 1000], params)
        preds.append(np.argmax(cache["Z2"], axis=1))
    return np.concatenate(preds)


def accuracy(preds, Y):
    return float(np.mean(preds == Y))


def train(X, Y, epochs, batch_size, lr, params=None):
    if params is None:
        params = init_params(F=8)

    n_batches = (len(X) + batch_size - 1) // batch_size

    for ep in range(1, epochs + 1):
        t0 = time.time()
        loss_sum, correct = 0.0, 0

        for step, (Xb, Yb) in enumerate(batches(X, Y, batch_size), 1):
            A2, cache = forward(Xb, params)
            loss_sum += loss_fn(A2, Yb)
            correct += int(np.sum(np.argmax(cache["Z2"], axis=1) == Yb))

            grads = backward(cache, Yb, params)
            for k in params:
                params[k] -= lr * grads[k]

            print(f"epoch {ep}/{epochs} [{step}/{n_batches}]", end="\r")

        dt = time.time() - t0
        print(f"epoch {ep}/{epochs} - loss: {loss_sum / n_batches:.4f} - acc: {correct / len(X):.4f} ({dt:.1f}s)")

    return params


# not complete int8 quantization (weights only, biases stay 32-bit)

def quantize(W):
    m = float(np.max(np.abs(W)))
    if m == 0:
        return np.zeros(W.shape, dtype=np.int8), np.float32(1.0)
    scale = m / 127.0
    W_q = np.clip(np.round(W / scale), -127, 127).astype(np.int8)
    return W_q, np.float32(scale)


def quantize_model(params):
    pq = {"b1": params["b1"].copy(), "b2": params["b2"].copy()}
    scales = {}
    for k in ("W1", "W2"):
        pq[k], scales[k] = quantize(params[k])
    return pq, scales


def dequantize_model(pq, scales):
    out = {"b1": pq["b1"], "b2": pq["b2"]}
    for k in ("W1", "W2"):
        out[k] = pq[k].astype(np.float32) * scales[k]
    return out


# structured filter pruning (drop filters with smallest L1 norm)

def prune_filters(params, n_remove):
    W1, b1, W2, b2 = params["W1"], params["b1"], params["W2"], params["b2"]
    F = W1.shape[0]
    F_keep = F - n_remove

    scores = np.array([np.sum(np.abs(W1[f])) for f in range(F)], dtype=np.float32)
    kept = np.sort(np.argsort(scores)[::-1][:F_keep])

    map_size = 13 * 13
    new_W1 = np.zeros((F_keep, 3, 3), dtype=np.float32)
    new_b1 = np.zeros(F_keep, dtype=np.float32)
    new_W2 = np.zeros((F_keep * map_size, 10), dtype=np.float32)

    for i_new, i_old in enumerate(kept):
        new_W1[i_new] = W1[i_old]
        new_b1[i_new] = b1[i_old]
        new_W2[i_new * map_size:(i_new + 1) * map_size, :] = W2[i_old * map_size:(i_old + 1) * map_size, :]

    return {"W1": new_W1, "b1": new_b1, "W2": new_W2, "b2": b2.copy()}, kept


# pure-integer model (exact match for the FPGA)

def scale_to_mult(m_real, bits=15):
    # approximate m_real in (0, 1) as M / 2^shift so hardware only does mult + shift
    mant, exp = np.frexp(m_real)
    M = int(round(float(mant) * (1 << bits)))
    shift = int(bits - exp)
    if M == (1 << bits):
        M >>= 1
        shift -= 1
    assert 0 < shift < 48
    return M, shift


def calibrate_act(params, X_calib, percentile=99.99):
    vals = []
    for i in range(0, len(X_calib), 500):
        Z1, _ = conv_fwd(X_calib[i:i + 500], params["W1"], params["b1"])
        vals.append(relu(Z1).ravel())
    return float(np.percentile(np.concatenate(vals), percentile)) / 255.0


def build_int_model(params, X_calib):
    W1_q, s_w1 = quantize(params["W1"])
    W2_q, s_w2 = quantize(params["W2"])
    s_w1, s_w2 = float(s_w1), float(s_w2)
    s_a1 = calibrate_act(params, X_calib)

    # biases live in accumulator scale (int32)
    b1_q = np.round(params["b1"].astype(np.float64) / (S_X * s_w1)).astype(np.int32)
    b2_q = np.round(params["b2"].astype(np.float64) / (s_a1 * s_w2)).astype(np.int32)

    M1, n1 = scale_to_mult(S_X * s_w1 / s_a1)
    return {"W1": W1_q, "b1": b1_q, "W2": W2_q, "b2": b2_q, "M1": M1, "n1": n1,
            "s_w1": s_w1, "s_w2": s_w2, "s_a1": s_a1}


def int_infer(X_u8, qm):
    N = X_u8.shape[0]
    F = qm["W1"].shape[0]
    X = X_u8.astype(np.int32)

    # conv 3x3 in int32
    patches = np.zeros((N, 26, 26, 3, 3), dtype=np.int32)
    for u in range(3):
        for v in range(3):
            patches[:, :, :, u, v] = X[:, u:u + 26, v:v + 26]
    Z = (patches.reshape(N * 26 * 26, 9) @ qm["W1"].reshape(F, 9).astype(np.int32).T
         + qm["b1"].reshape(1, F))
    Z = Z.reshape(N, 26, 26, F).transpose(0, 3, 1, 2)

    # ReLU + requant to uint8 (int64 to avoid overflow on acc * M1)
    acc = np.maximum(Z, 0).astype(np.int64)
    n1 = qm["n1"]
    A = np.clip((acc * qm["M1"] + (1 << (n1 - 1))) >> n1, 0, 255).astype(np.uint8)

    # maxpool 2x2
    pool = A.reshape(N, F, 13, 2, 13, 2).max(axis=(3, 5))

    # dense in int32, no softmax
    Pf = pool.reshape(N, -1).astype(np.int32)
    logits = (Pf @ qm["W2"].astype(np.int32) + qm["b2"].reshape(1, 10)).astype(np.int32)
    return {"logits": logits, "pool": pool}


def int_infer_scalar(img_u8, qm):
    # slow loop version on 1 image to double-check int_infer
    F = qm["W1"].shape[0]
    M1, n1 = qm["M1"], qm["n1"]

    pool = [[[0] * 13 for _ in range(13)] for _ in range(F)]
    for f in range(F):
        act = [[0] * 26 for _ in range(26)]
        for i in range(26):
            for j in range(26):
                acc = int(qm["b1"][f])
                for u in range(3):
                    for v in range(3):
                        acc += int(img_u8[i + u, j + v]) * int(qm["W1"][f, u, v])
                acc = max(acc, 0)
                a = (acc * M1 + (1 << (n1 - 1))) >> n1
                act[i][j] = min(a, 255)
        for i in range(13):
            for j in range(13):
                pool[f][i][j] = max(act[2 * i][2 * j], act[2 * i][2 * j + 1],
                                    act[2 * i + 1][2 * j], act[2 * i + 1][2 * j + 1])

    logits = [int(qm["b2"][k]) for k in range(10)]
    for f in range(F):
        for i in range(13):
            for j in range(13):
                idx = f * 169 + i * 13 + j
                x = pool[f][i][j]
                for k in range(10):
                    logits[k] += x * int(qm["W2"][idx, k])
    return logits, pool


def check_int_model(X_u8, qm, n=3):
    ref = int_infer(X_u8[:n], qm)
    for i in range(n):
        logits, pool = int_infer_scalar(X_u8[i], qm)
        assert logits == ref["logits"][i].tolist()
        assert np.array_equal(np.array(pool), ref["pool"][i])
    print(f"scalar vs vectorized check ok ({n} images)")


def predict_int(X_u8, qm):
    preds = []
    for i in range(0, len(X_u8), 1000):
        out = int_infer(X_u8[i:i + 1000], qm)
        preds.append(np.argmax(out["logits"], axis=1))
    return np.concatenate(preds)

# export .mem files for verilog ($readmemh)

def write_mem(path, values, n_bytes):
    mask = (1 << (8 * n_bytes)) - 1
    fmt = "{:0" + str(2 * n_bytes) + "x}"
    with open(path, "w") as f:
        for v in np.asarray(values).reshape(-1):
            f.write(fmt.format(int(v) & mask) + "\n")   # 2's complement

def export_fpga(qm, X_test_u8, Y_test, out_dir="export_fpga", n_test=200, n_debug=3, n_rom=50):
    os.makedirs(out_dir, exist_ok=True)
    F = qm["W1"].shape[0]

    write_mem(f"{out_dir}/W1.mem", qm["W1"], 1)
    write_mem(f"{out_dir}/b1.mem", qm["b1"], 4)
    write_mem(f"{out_dir}/W2.mem", qm["W2"], 1)
    write_mem(f"{out_dir}/b2.mem", qm["b2"], 4)

    imgs = X_test_u8[:n_test]
    out = int_infer(imgs, qm)
    write_mem(f"{out_dir}/test_images.mem", imgs, 1)
    write_mem(f"{out_dir}/test_labels.mem", Y_test[:n_test], 1)
    write_mem(f"{out_dir}/expected_logits.mem", out["logits"], 4)
    write_mem(f"{out_dir}/expected_pred.mem", np.argmax(out["logits"], axis=1), 1)
    write_mem(f"{out_dir}/expected_pool.mem", out["pool"][:n_debug], 1)

    # images baked into the DE10-Lite on-chip ROM
    write_mem(f"{out_dir}/rom_images.mem", X_test_u8[:n_rom], 1)
    write_mem(f"{out_dir}/rom_labels.mem", Y_test[:n_rom], 1)

    with open(f"{out_dir}/params.vh", "w") as f:
        f.write("// generated by cnn_fpga.py\n")
        f.write(f"localparam integer NB_FILTRES      = {F};\n")
        f.write(f"localparam integer NB_IMAGES_TEST  = {n_test};\n")
        f.write(f"localparam integer NB_IMAGES_DEBUG = {n_debug};\n")
        f.write(f"localparam integer NB_IMAGES_ROM   = {n_rom};\n")
        f.write(f"localparam integer REQUANT_M1      = {qm['M1']};\n")
        f.write(f"localparam integer REQUANT_SHIFT1  = {qm['n1']};\n")

    print(f"exported to {out_dir}/ (F={F}, M1={qm['M1']}, shift={qm['n1']}, rom={n_rom})")

def main():
    np.random.seed(SEED)
    X_train, Y_train, X_test, Y_test = load_data()
    X_test_u8 = to_uint8(X_test)
    rows = []

    print("1. training float32 (F=8)")
    p_native = train(X_train, Y_train, epochs=3, batch_size=64, lr=0.05)
    acc = accuracy(predict(X_test, p_native), Y_test) * 100
    print(f"   test acc: {acc:.2f}%")
    rows.append(("float32 (F=8)", acc, sum(v.size for v in p_native.values()),
                 sum(v.nbytes for v in p_native.values())))

    print("\n2. pruning 2 filters -> F=6")
    p_pruned, kept = prune_filters(p_native, n_remove=2)
    acc = accuracy(predict(X_test, p_pruned), Y_test) * 100
    print(f"   kept filters: {kept.tolist()} | test acc: {acc:.2f}%")
    rows.append(("pruned (f32, F=6)", acc, sum(v.size for v in p_pruned.values()),
                 sum(v.nbytes for v in p_pruned.values())))

    print("\n3. fine-tuning (1 epoch) + int8 weights")
    p_ft = train(X_train, Y_train, epochs=1, batch_size=64, lr=0.01,
                 params={k: v.copy() for k, v in p_pruned.items()})
    pq, sc = quantize_model(p_ft)
    preds_quant = predict(X_test, dequantize_model(pq, sc))
    acc = accuracy(preds_quant, Y_test) * 100
    print(f"   test acc (int8 weights): {acc:.2f}%")
    rows.append(("pruned + ft + int8", acc, sum(v.size for v in pq.values()),
                 sum(v.nbytes for v in pq.values()) + sum(s.nbytes for s in sc.values())))

    print("\n4. pure-integer model (FPGA)")
    qm = build_int_model(p_ft, X_train[:2000])
    check_int_model(X_test_u8, qm, n=3)
    preds_int = predict_int(X_test_u8, qm)
    acc = accuracy(preds_int, Y_test) * 100
    int_params = qm["W1"].size + qm["b1"].size + qm["W2"].size + qm["b2"].size
    int_mem = qm["W1"].nbytes + qm["b1"].nbytes + qm["W2"].nbytes + qm["b2"].nbytes + 10
    rows.append(("pure integer (FPGA)", acc, int_params, int_mem))

    print(f"   test acc: {acc:.2f}% | match vs weights-only quant: {np.mean(preds_int == preds_quant) * 100:.2f}%")
    export_fpga(qm, X_test_u8, Y_test)

    print("\nresults:")
    ref_mem = rows[0][3]
    for name, acc, n_p, mem in rows:
        print(f"  {name:<22} {acc:6.2f}%  {n_p:6d} params  {mem:6d} B  ({ref_mem / mem:.2f}x)")

if __name__ == "__main__":
    main()