fn main() {
    println!("freecps-cli {}", freecps_cli::VERSION);
    let r = freecps_cli::core::freeprob::semicircle_cumulants(0.5, 8);
    println!("semicircle cumulants (first 8): {r:?}");
}
