# 계산 그래프와 연쇄법칙: f = w*x + b

class Dot:
    """곱셈(내적) 노드: g = w*x"""

    def forward(self, w, x):
        self.w, self.x = w, x
        return sum(wi * xi for wi, xi in zip(w, x))

    def backward(self, dout):
        dw = [dout * xi for xi in self.x]
        dx = [dout * wi for wi in self.w]
        return dw, dx


class Add:
    """덧셈 노드: f = g + b"""

    def forward(self, g, b):
        return g + b

    def backward(self, dout):
        return dout, dout


def forward_backward(w, x, b):
    dot, add = Dot(), Add()

    # 순방향 계산
    g = dot.forward(w, x)
    f = add.forward(g, b)

    # 역방향 계산
    df = 1.0
    dg, db = add.backward(df)
    dw, dx = dot.backward(dg)

    return f, g, {"f": df, "g": dg, "b": db, "w": dw, "x": dx}


def numeric_grad(w, x, b, eps=1e-6):
    # 수치 미분으로 검산
    def f_of(w, x, b):
        return sum(wi * xi for wi, xi in zip(w, x)) + b

    base = f_of(w, x, b)

    dw = [(f_of(w[:i] + [wi + eps] + w[i+1:], x, b) - base) / eps
          for i, wi in enumerate(w)]

    dx = [(f_of(w, x[:i] + [xi + eps] + x[i+1:], b) - base) / eps
          for i, xi in enumerate(x)]

    db = (f_of(w, x, b + eps) - base) / eps

    return dw, dx, db


if __name__ == "__main__":
    w, x, b = [2.0, 4.0], [3.0, 5.0], 5.0

    f, g, grad = forward_backward(w, x, b)

    print(f"입력    w={w} x={x} b={b}")
    print(f"순방향    g = w·x = {g}     f = g + b = {f}")

    print("\n역방향 (연쇄법칙)")
    print(f"  ∂f/∂f = {grad['f']}")
    print(f"  ∂f/∂g = {grad['g']}")
    print(f"  ∂f/∂b = {grad['b']}")
    print(f"  ∂f/∂w = {grad['w']}")
    print(f"  ∂f/∂x = {grad['x']}")

    nw, nx, nb = numeric_grad(w, x, b)

    print("\n수치 미분으로 검산")
    print(f"  ∂f/∂w ≈ {[round(v, 6) for v in nw]}")
    print(f"  ∂f/∂x ≈ {[round(v, 6) for v in nx]}")
    print(f"  ∂f/∂b ≈ {round(nb, 6)}")

    print("\nb를 1 올리면? f:", f, "→",
          forward_backward(w, x, b + 1)[0])

    print("w1을 1 올리면? f:", f, "→",
          forward_backward([w[0] + 1, w[1]], x, b)[0])
