class Mul:
    """곱셈 노드: 역방향에서 상대편 입력을 곱해 돌려보낸다"""

    def forward(self, a, b):
        self.a, self.b = a, b
        return a * b

    def backward(self, dout):
        return dout * self.b, dout * self.a


class Add:
    """덧셈 노드: 역방향에서 기울기를 양쪽에 그대로 넘긴다"""

    def forward(self, a, b):
        return a + b

    def backward(self, dout):
        return dout, dout


def run(w, x, b, verbose=True):
    mul, add = Mul(), Add()

    # 1. Forward
    g = mul.forward(w, x)
    f = add.forward(g, b)

    # 2. Backward
    df = 1.0
    dg, db = add.backward(df)
    dw, dx = mul.backward(dg)

    if verbose:
        print("① Forward")
        print(f"  g = w × x = {w} × {x} = {g}")
        print(f"  f = g + b = {g} + {b} = {f}")

        print("② Backward")
        print(f"  ∂f/∂f = {df}")
        print(f"  ∂f/∂g = {dg}   ∂f/∂b = {db}")
        print(f"  ∂f/∂w = {dg} × {x} = {dw}")
        print(f"  ∂f/∂x = {dg} × {w} = {dx}")

    return f, {"w": dw, "x": dx, "b": db, "g": dg, "f": df}


def verify(w, x, b):
    """각 입력을 1 올렸을 때 f가 얼마나 움직이는지 확인"""
    base, grads = run(w, x, b, verbose=False)

    print("③ 검산 - 입력을 1 올리면 f가 얼마나 움직이나?")
    print("  입력       원래 f     바꾼 뒤 f     변화      기울기")

    for name, new in (
        ("w", (w + 1, x, b)),
        ("x", (w, x + 1, b)),
        ("b", (w, x, b + 1)),
    ):
        after = run(*new, verbose=False)[0]
        print(f"  {name:<8}{base:<12.1f}{after:<12.1f}"
              f"{after - base:<10.1f}{grads[name]:.1f}")


if __name__ == "__main__":
    W, X, B = -2.0, 5.0, 3.0

    run(W, X, B)
    verify(W, X, B)

    print("\n④ f를 x의 함수로 보면 f = w × x + b = -2x + 3")
    print(f"   {'x':>4} {'f':>8}")

    for xi in range(3, 8):
        print(f"   {xi:>4} {W * xi + B:>8.1f}")

    print("\n→ x가 1 늘 때마다 f는 2씩 줄어든다.")
    print("  직선의 기울기 = ∂f/∂x = w")
