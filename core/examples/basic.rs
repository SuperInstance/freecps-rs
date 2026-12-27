use freecps_core::freeprob as fp;

fn main() {
    // Phi* of a semicircle of variance 0.5 must be exactly 2.
    let r = fp::semicircle_cumulants(0.5, 50);
    let m = fp::moments_from_cumulants(&r, 50);
    let phi_star = fp::chebyshev_phi_star(&m, 2.0 * 0.5_f64.sqrt(), 24)
        .partial
        .last()
        .copied()
        .unwrap();
    println!("Phi* = {phi_star:.12} (exact 2)");
    assert!((phi_star - 2.0).abs() < 1e-12);
}
