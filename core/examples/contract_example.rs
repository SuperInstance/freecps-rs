// Compile-verified copy of the CONTRACT.md example.
fn main() {
    use freecps_core::freeprob::{g_semicircle, Complex};
    let g = g_semicircle(0.5);
    assert_eq!(g(Complex::new(0.0, 0.5)).im, -1.0);
}
