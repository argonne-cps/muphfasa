// CollisionParams.H — Host-side resolution of the collision-model inputs.
//
// Turns lbm.collision_model, the viscous relaxation time tau (lbm.tau or
// derived from lbm.u_lat, see UnitConverter), lbm.magic_param / lbm.omega_minus
// and the lbm.mrt.s_* overrides into the relaxation rates the kernels use.
// It never aborts: problems are collected in a RateReport so util/input_info
// can list them; the solver aborts on any error.
//
//   all models : omega+ = 1/tau sets the shear viscosity nu = cs2 (tau - 1/2)
//   TRT, MRT   : omega- from lbm.omega_minus, or from the magic parameter
//                Lambda = (tau+ - 1/2)(tau- - 1/2) (lbm.magic_param, default 1/4)
//   MRT        : shear rows at omega+, other classes default to omega+ (even)
//                or omega- (odd), i.e. TRT; each class can be overridden.
// Header-only and light (no kernels): util/input_info includes it.

#ifndef MUPHFASA_COLLISION_PARAMS_H
#define MUPHFASA_COLLISION_PARAMS_H

#include "MRTBasis.H"

#include <AMReX_REAL.H>

#include <array>
#include <cmath>
#include <optional>
#include <sstream>
#include <string>
#include <utility>
#include <vector>

namespace muphfasa {

// lbm.mrt.<key> per MomentClass ("" = not an input: conserved, and shear = 1/tau)
inline constexpr const char* kMrtRateKey[kNumMomentClasses] = {
    "", "", "s_e", "s_eps", "s_pi", "s_zeta", "s_q", "s_m", "s_t"
};
// Rate name per class as reported (job_info, summaries)
inline constexpr const char* kMrtRateName[kNumMomentClasses] = {
    "", "s_nu", "s_e", "s_eps", "s_pi", "s_zeta", "s_q", "s_m", "s_t"
};
inline constexpr amrex::Real kDefaultMagicParam = amrex::Real(0.25);

struct CollisionInputs {
    std::string model = "BGK";
    std::optional<amrex::Real> magic_param;
    std::optional<amrex::Real> omega_minus;
    std::array<std::optional<amrex::Real>, kNumMomentClasses> mrt{};
    std::vector<std::string> bad_mrt_keys;   // lbm.mrt.* entries that are not rate inputs
};

enum class MinusSource { None, Default, MagicParam, OmegaMinus };

struct CollisionRates {
    std::string model;
    amrex::Real tau_plus{}, omega_plus{};
    amrex::Real tau_minus{}, omega_minus{}, magic_param{};
    MinusSource minus_source = MinusSource::None;
    std::array<amrex::Real, kNumMomentClasses> rate{};   // MRT, by MomentClass
    std::array<bool, kNumMomentClasses> user_set{};
    unsigned class_mask = 0;                              // MomentClasses the lattice has
};

struct RateReport {
    std::vector<std::string> errors, warnings, notes;
};

// MomentClasses present in a lattice's MRT basis (0 for an unknown name).
// Only the lattices of the build dimension exist (LatticeDescriptor.H).
inline unsigned mrtClassMask(const std::string& lattice)
{
#if (AMREX_SPACEDIM == 2)
    if (lattice == "D2Q5")  { return mrt::classMask<D2Q5>(); }
    if (lattice == "D2Q9")  { return mrt::classMask<D2Q9>(); }
#else
    if (lattice == "D3Q7") { return mrt::classMask<D3Q7>(); }
    if (lattice == "D3Q15") { return mrt::classMask<D3Q15>(); }
    if (lattice == "D3Q19") { return mrt::classMask<D3Q19>(); }
    if (lattice == "D3Q27") { return mrt::classMask<D3Q27>(); }
#endif
    return 0;
}

inline bool hasClass(unsigned mask, MomentClass c)
{
    return (mask >> static_cast<int>(c)) & 1u;
}

namespace detail {
inline std::string num(amrex::Real v)
{
    std::ostringstream os;
    os.precision(10);
    os << v;
    return os.str();
}
} // namespace detail

inline CollisionRates resolveCollisionRates(const CollisionInputs& in, amrex::Real tau_plus,
                                            const std::string& lattice, RateReport& rep)
{
    using amrex::Real;
    using detail::num;

    CollisionRates r;
    r.model = in.model;
    r.tau_plus = tau_plus;
    r.class_mask = mrtClassMask(lattice);

    const bool trt_keys = in.magic_param.has_value() || in.omega_minus.has_value();
    bool mrt_keys = !in.bad_mrt_keys.empty();
    for (const auto& v : in.mrt) { mrt_keys = mrt_keys || v.has_value(); }

    if (in.model != "BGK" && in.model != "TRT" && in.model != "MRT") {
        rep.errors.push_back("unknown lbm.collision_model \"" + in.model + "\" (expected BGK | TRT | MRT)");
        return r;
    }
    if (!(tau_plus > Real(0.5))) {
        rep.errors.push_back("relaxation time tau = " + num(tau_plus) +
                             " must be > 1/2 (it sets the viscosity nu = cs2 (tau - 1/2))");
        return r;
    }
    r.omega_plus = Real(1.0) / tau_plus;

    if (in.model == "BGK") {
        r.omega_minus = r.omega_plus;
        r.tau_minus = tau_plus;
        r.magic_param = (tau_plus - Real(0.5)) * (tau_plus - Real(0.5));
        if (trt_keys || mrt_keys) {
            rep.warnings.push_back("lbm.magic_param / lbm.omega_minus / lbm.mrt.* are ignored with "
                                   "lbm.collision_model = BGK (BGK has magic parameter (tau - 1/2)^2 = " +
                                   num(r.magic_param) + ")");
        }
        return r;
    }

    // ── TRT and MRT: omega- ───────────────────────────────────────────────
    if (in.magic_param && in.omega_minus) {
        rep.errors.push_back("lbm.magic_param and lbm.omega_minus were both specified; give only one "
                             "(omega_minus = 1/(1/2 + magic_param/(tau - 1/2)))");
    } else if (in.omega_minus) {
        const Real om = *in.omega_minus;
        if (!(om > 0 && om < 2)) {
            rep.errors.push_back("lbm.omega_minus = " + num(om) + " must satisfy 0 < omega_minus < 2");
        } else {
            r.omega_minus = om;
            r.tau_minus = Real(1.0) / om;
            r.magic_param = (tau_plus - Real(0.5)) * (r.tau_minus - Real(0.5));
            r.minus_source = MinusSource::OmegaMinus;
        }
    } else {
        const Real lambda = in.magic_param.value_or(kDefaultMagicParam);
        if (!(lambda > 0)) {
            rep.errors.push_back("lbm.magic_param = " + num(lambda) + " must be > 0 "
                                 "(magic_param = (tau+ - 1/2)(tau- - 1/2); 0.25 = most stable, "
                                 "0.1875 = exact halfway bounce-back walls)");
        } else {
            r.magic_param = lambda;
            r.tau_minus = Real(0.5) + lambda / (tau_plus - Real(0.5));
            r.omega_minus = Real(1.0) / r.tau_minus;
            r.minus_source = in.magic_param ? MinusSource::MagicParam : MinusSource::Default;
        }
    }

    if (in.model == "TRT") {
        if (mrt_keys) {
            rep.warnings.push_back("lbm.mrt.* rates are ignored with lbm.collision_model = TRT");
        }
        return r;
    }

    // ── MRT: one rate per moment class ────────────────────────────────────
    r.rate[static_cast<int>(MomentClass::Shear)] = r.omega_plus;
    bool any_set = false;
    for (int c = static_cast<int>(MomentClass::Bulk); c < kNumMomentClasses; ++c) {
        const auto cls = static_cast<MomentClass>(c);
        const bool present = hasClass(r.class_mask, cls);
        if (in.mrt[c]) {
            any_set = true;
            r.user_set[c] = true;
            const Real s = *in.mrt[c];
            if (!(s > 0 && s < 2)) {
                rep.errors.push_back(std::string("lbm.mrt.") + kMrtRateKey[c] + " = " + num(s) +
                                     " must satisfy 0 < s < 2");
            }
            if (!present) {
                rep.warnings.push_back(std::string("lbm.mrt.") + kMrtRateKey[c] + " has no effect on " +
                                       lattice + " (it has no such moments)");
            }
            r.rate[c] = s;
        } else {
            r.rate[c] = isOddClass(cls) ? r.omega_minus : r.omega_plus;
        }
    }
    for (const auto& key : in.bad_mrt_keys) {
        if (key == "lbm.mrt.s_nu") {
            rep.errors.push_back("lbm.mrt.s_nu is not an input: the shear rate is 1/tau, set by lbm.tau "
                                 "or lbm.u_lat (with units.Re / units.nu_phys)");
            continue;
        }
        std::string valid;
        for (int c = static_cast<int>(MomentClass::Bulk); c < kNumMomentClasses; ++c) {
            if (hasClass(r.class_mask, static_cast<MomentClass>(c))) {
                valid += std::string(valid.empty() ? "" : " ") + kMrtRateKey[c];
            }
        }
        rep.errors.push_back("unknown key " + key + " (valid lbm.mrt keys for " + lattice + ": " + valid + ")");
    }
    if (!any_set && in.bad_mrt_keys.empty()) {
        rep.notes.push_back("MRT with all-default rates is identical to TRT; TRT is cheaper");
    }
    if (any_set) {
        // Odd classes the lattice has (q, m, and t on D3Q27): wall exactness needs one shared rate.
        std::string odd_keys;
        Real odd_rate = Real(0);
        bool first = true, odd_differ = false;
        for (int c = 0; c < kNumMomentClasses; ++c) {
            const auto cls = static_cast<MomentClass>(c);
            if (!isOddClass(cls) || !hasClass(r.class_mask, cls)) { continue; }
            odd_keys += std::string(first ? "" : ", ") + kMrtRateKey[c];
            if (!first && r.rate[c] != odd_rate) { odd_differ = true; }
            odd_rate = r.rate[c];
            first = false;
        }
        if (odd_differ) {
            rep.notes.push_back("odd-class rates (" + odd_keys + ") differ: the magic-parameter wall "
                                "exactness (e.g. magic_param = 3/16) needs every odd class at the same rate");
        }
    }
    return r;
}

// "collision.<key> = <value>" pairs for job_info and restart comparison.
inline std::vector<std::pair<std::string, std::string>> collisionKeyValues(const CollisionRates& r)
{
    std::vector<std::pair<std::string, std::string>> kv;
    auto add = [&] (const std::string& k, amrex::Real v) {
        std::ostringstream os;
        os.precision(17);
        os << v;
        kv.emplace_back("collision." + k, os.str());
    };
    kv.emplace_back("collision.model", r.model);
    add("tau_plus", r.tau_plus);
    add("omega_plus", r.omega_plus);
    if (r.model == "TRT" || r.model == "MRT") {
        add("tau_minus", r.tau_minus);
        add("omega_minus", r.omega_minus);
        add("magic_param", r.magic_param);
        const char* src = r.minus_source == MinusSource::OmegaMinus ? "omega_minus"
                        : r.minus_source == MinusSource::MagicParam ? "magic_param" : "default";
        kv.emplace_back("collision.omega_minus_from", src);
    }
    if (r.model == "MRT") {
        for (int c = static_cast<int>(MomentClass::Shear); c < kNumMomentClasses; ++c) {
            if (hasClass(r.class_mask, static_cast<MomentClass>(c))) {
                add(kMrtRateName[c], r.rate[c]);
            }
        }
    }
    return kv;
}

// One-line human summary, e.g. "TRT: omega+ = 1.25, omega- = 0.75 (magic parameter 0.25, default)".
inline std::string collisionSummary(const CollisionRates& r)
{
    using detail::num;
    std::string s = r.model + ": tau = " + num(r.tau_plus) + ", omega = " + num(r.omega_plus);
    if (r.model == "TRT" || r.model == "MRT") {
        const char* src = r.minus_source == MinusSource::OmegaMinus ? "from lbm.omega_minus"
                        : r.minus_source == MinusSource::MagicParam ? "from lbm.magic_param" : "default";
        s = r.model + ": omega+ = " + num(r.omega_plus) + " (tau+ = " + num(r.tau_plus) + "), omega- = " +
            num(r.omega_minus) + " (tau- = " + num(r.tau_minus) + "), magic parameter " +
            num(r.magic_param) + " (" + src + ")";
    }
    if (r.model == "MRT") {
        s += "; rates";
        for (int c = static_cast<int>(MomentClass::Shear); c < kNumMomentClasses; ++c) {
            if (hasClass(r.class_mask, static_cast<MomentClass>(c))) {
                s += std::string(" ") + kMrtRateName[c] + "=" + num(r.rate[c]) + (r.user_set[c] ? "*" : "");
            }
        }
        s += " (* = set by lbm.mrt)";
    }
    return s;
}

} // namespace muphfasa

#endif // MUPHFASA_COLLISION_PARAMS_H
