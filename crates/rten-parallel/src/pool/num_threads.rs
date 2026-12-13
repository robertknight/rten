//! Choice of the number of threads in the global pool.

use std::env;

/// Return the optimal number of cores to use for maximum performance.
///
/// This may be less than the total number of cores on systems with heterogenous
/// cores (eg. a mix of performance and efficiency).
fn optimal_core_count() -> usize {
    #[allow(unused_mut)]
    let mut core_count = num_cpus::get_physical().max(1);

    #[cfg(target_os = "macos")]
    {
        use rten_base::macos::sysctl_int;
        if let Ok(perf_core_count) = sysctl_int(c"hw.perflevel0.physicalcpu") {
            core_count = core_count.clamp(1, perf_core_count as usize);
        }
    }

    core_count
}

/// Return the number of threads to create in the global pool.
///
/// This is the value of the `RTEN_NUM_THREADS` environment variable if it is
/// set to a number, clamped to between 1 and the logical core count.
/// Otherwise it is the optimal core count.
pub(super) fn default_num_threads() -> usize {
    env::var_os("RTEN_NUM_THREADS")
        .and_then(|var| var.to_string_lossy().parse::<usize>().ok())
        .map(|requested| requested.clamp(1, num_cpus::get()))
        .unwrap_or_else(optimal_core_count)
}

#[cfg(test)]
mod tests {
    use super::optimal_core_count;

    #[test]
    fn test_optimal_core_count() {
        let max_cores = num_cpus::get_physical();
        let opt_cores = optimal_core_count();
        assert!(opt_cores >= 1 && opt_cores <= max_cores);
    }
}
