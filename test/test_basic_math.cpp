/***************************************************************************
 * Copyright (c) Johan Mabille, Sylvain Corlay, Wolf Vollprecht and         *
 * Martin Renou                                                             *
 * Copyright (c) QuantStack                                                 *
 * Copyright (c) Serge Guelton                                              *
 *                                                                          *
 * Distributed under the terms of the BSD 3-Clause License.                 *
 *                                                                          *
 * The full license is in the file LICENSE, distributed with this software. *
 ****************************************************************************/

#include "xsimd/xsimd.hpp"
#ifndef XSIMD_NO_SUPPORTED_ARCHITECTURE

#include "test_utils.hpp"

#include <cfenv>

#ifndef __FAST_MATH__
namespace detail
{
    template <class T, bool is_int = std::is_integral_v<typename T::value_type>>
    struct infinity_tester
    {
        static void test_isfinite()
        {
            T input(1);
            INFO("input: ", input);
            CHECK_UNARY(xsimd::all(xsimd::isfinite(input)));
        }

        static void test_isinf()
        {
            T input(1);
            INFO("input: ", input);
            CHECK_FALSE(xsimd::any(xsimd::isinf(input)));
        }
    };

    template <class T>
    struct infinity_tester<T, false>
    {
        static void test_isfinite()
        {
            T input = xsimd::infinity<T>();
            CHECK_FALSE(xsimd::any(xsimd::isfinite(input)));
        }
        static void test_isinf()
        {
            T input = xsimd::infinity<T>();
            CHECK_UNARY(xsimd::all(xsimd::isinf(input)));
        }
    };
}
#endif

template <class B>
struct basic_math_test
{
    using batch_type = B;
    using value_type = typename B::value_type;
    static constexpr size_t size = B::size;
    using array_type = std::array<value_type, size>;

    array_type lhs;
    array_type rhs;
    array_type clip_input;
    array_type from_input;

    basic_math_test()
    {
        for (size_t i = 0; i < size; ++i)
        {
            lhs[i] = value_type(i) / 4 + value_type(1.2) * std::sqrt(value_type(i + 0.25)) + value_type(1.);
            rhs[i] = value_type(10.2) / (i + 2) + value_type(0.25) + value_type(1.);
            clip_input[i] = static_cast<value_type>(i) * value_type(0.25);
            from_input[i] = rhs[i] - value_type(1);
        }
    }

    void test_fmod() const
    {
        array_type expected;
        std::transform(
            lhs.cbegin(), lhs.cend(), rhs.cbegin(), expected.begin(),
            [](const value_type& l, const value_type& r)
            { return std::fmod(l, r); });
        batch_type res = xsimd::fmod(batch_lhs(), batch_rhs());
        CHECK_BATCH_EQ(res, expected);
    }

    void test_remainder() const
    {
        array_type expected;
        std::transform(lhs.cbegin(), lhs.cend(), rhs.cbegin(), expected.begin(),
                       [](const value_type& l, const value_type& r)
                       { return std::remainder(l, r); });
        batch_type res = xsimd::remainder(batch_lhs(), batch_rhs());
        CHECK_BATCH_EQ(res, expected);
    }

    void test_fdim() const
    {
        array_type expected;
        std::transform(lhs.cbegin(), lhs.cend(), rhs.cbegin(), expected.begin(),
                       [](const value_type& l, const value_type& r)
                       { return std::fdim(l, r); });
        batch_type res = xsimd::fdim(batch_lhs(), batch_rhs());
        CHECK_BATCH_EQ(res, expected);
    }

    void test_clip()
    {
        value_type clip_lo = static_cast<value_type>(0.5);
        value_type clip_hi = static_cast<value_type>(1.);
        array_type expected;
        std::transform(clip_input.cbegin(), clip_input.cend(), expected.begin(),
                       [clip_lo, clip_hi](const value_type& l)
                       {
                           return l < clip_lo ? clip_lo : clip_hi < l ? clip_hi
                                                                      : l;
                       });
        batch_type res = xsimd::clip(batch_clip_input(), batch_type(clip_lo), batch_type(clip_hi));
        CHECK_BATCH_EQ(res, expected);
    }

#ifndef __FAST_MATH__
    void test_isfinite()
    {
        detail::infinity_tester<batch_type>::test_isfinite();
    }

    void test_isinf()
    {
        detail::infinity_tester<batch_type>::test_isinf();
    }
#endif

    void test_nextafter()
    {
        array_type expected;
        std::transform(from_input.cbegin(), from_input.cend(), rhs.cbegin(), expected.begin(),
                       [](const value_type& l, const value_type& r)
                       { return std::nextafter(l, r); });
        batch_type res = xsimd::nextafter(batch_from_input(), batch_rhs());
        CHECK_BATCH_EQ(res, expected);
    }

private:
    batch_type batch_lhs() const
    {
        return batch_type::load_unaligned(lhs.data());
    }

    batch_type batch_rhs() const
    {
        return batch_type::load_unaligned(rhs.data());
    }

    batch_type batch_clip_input() const
    {
        return batch_type::load_unaligned(clip_input.data());
    }

    batch_type batch_from_input() const
    {
        return batch_type::load_unaligned(from_input.data());
    }
};

TEST_CASE_TEMPLATE("[basic math tests]", B, BATCH_MATH_TYPES)
{
    basic_math_test<B> Test;

    SUBCASE("fmod") { Test.test_fmod(); }
    SUBCASE("remainder") { Test.test_remainder(); }
    SUBCASE("fdim") { Test.test_fdim(); }
    SUBCASE("clip") { Test.test_clip(); }
#ifndef __FAST_MATH__
    SUBCASE("isfinite") { Test.test_isfinite(); }
    SUBCASE("isinf") { Test.test_isinf(); }
#endif
    SUBCASE("nextafter") { Test.test_nextafter(); }
}

TEST_CASE_TEMPLATE("[exact remainder regression tests]", B, BATCH_FLOAT_TYPES)
{
    using T = typename B::value_type;
    const T large = std::ldexp(T(1), std::numeric_limits<T>::digits + 1);
#if !defined(__FAST_MATH__) && !defined(_M_FP_FAST)
    // Fast-math may flush subnormal operands to zero.
    const T denormal = std::numeric_limits<T>::denorm_min();
#endif
    const std::vector<std::pair<T, T>> cases = {
        { T(33554432), T(3) }, { T(67108864), T(3) }, { T(16777222), T(3) }, { T(13), T(13) }, { T(1), T(0x1.555556p-1f) }, { T(1), T(0x1.5555555555556p-1) }, { large, T(3) }, { T(1), T(2) }, { T(3), T(2) }, { T(5), T(2) }, { T(7), T(2) }, { T(0), T(3) }, { T(-0.0), T(3) },
#if !defined(__FAST_MATH__) && !defined(_M_FP_FAST)
        { denormal * T(5), denormal * T(3) },
        { (std::numeric_limits<T>::min)(), denormal * T(3) },
#endif
        { (std::numeric_limits<T>::max)(), T(3) },
        { T(1), (std::numeric_limits<T>::max)() }
    };
    for (std::size_t offset = 0; offset < cases.size(); ++offset)
    {
        for (int signs = 0; signs < 4; ++signs)
        {
            T x[B::size], y[B::size], mod[B::size], rem[B::size];
            for (std::size_t i = 0; i < B::size; ++i)
            {
                const auto& pair = cases[(offset + i) % cases.size()];
                volatile T runtime_x = pair.first;
                volatile T runtime_y = pair.second;
                x[i] = (signs & 1) ? -runtime_x : runtime_x;
                y[i] = (signs & 2) ? -runtime_y : runtime_y;
            }
            xsimd::fmod(B::load_unaligned(x), B::load_unaligned(y)).store_unaligned(mod);
            xsimd::remainder(B::load_unaligned(x), B::load_unaligned(y)).store_unaligned(rem);
            for (std::size_t i = 0; i < B::size; ++i)
            {
                CAPTURE(offset);
                CAPTURE(signs);
                CAPTURE(i);
                CAPTURE(x[i]);
                CAPTURE(y[i]);
                CHECK_EQ(mod[i], std::fmod(x[i], y[i]));
                CHECK_EQ(rem[i], std::remainder(x[i], y[i]));
#if !defined(__FAST_MATH__) && !defined(_M_FP_FAST)
                if (mod[i] == T(0))
                    CHECK_EQ(std::signbit(mod[i]), std::signbit(x[i]));
                if (rem[i] == T(0))
                    CHECK_EQ(std::signbit(rem[i]), std::signbit(x[i]));
#endif
            }
        }
    }
    T x[B::size], y[B::size], mod[B::size], rem[B::size];
    for (std::size_t i = 0; i < B::size; ++i)
    {
        x[i] = T(33554432);
        y[i] = T(3);
    }
    xsimd::fmod(B::load_unaligned(x), B::load_unaligned(y)).store_unaligned(mod);
    xsimd::remainder(B::load_unaligned(x), B::load_unaligned(y)).store_unaligned(rem);
    for (std::size_t i = 0; i < B::size; ++i)
    {
        CHECK_EQ(mod[i], T(2));
        CHECK_EQ(rem[i], T(-1));
    }

#if !defined(__FAST_MATH__) && !defined(_M_FP_FAST)
    const T inf = std::numeric_limits<T>::infinity();
    const T nan = std::numeric_limits<T>::quiet_NaN();
    const std::pair<T, T> special[] = {
        { inf, T(3) }, { T(1), T(0) }, { T(1), T(-0.0) }, { nan, T(3) }, { T(1), nan }, { T(-1), inf }, { T(-0.0), inf }, { T(0), T(-3) }
    };
    for (std::size_t offset = 0; offset < sizeof(special) / sizeof(special[0]); ++offset)
    {
        for (std::size_t i = 0; i < B::size; ++i)
        {
            const auto& pair = special[(offset + i) % (sizeof(special) / sizeof(special[0]))];
            volatile T runtime_x = pair.first;
            volatile T runtime_y = pair.second;
            x[i] = runtime_x;
            y[i] = runtime_y;
        }
        xsimd::fmod(B::load_unaligned(x), B::load_unaligned(y)).store_unaligned(mod);
        xsimd::remainder(B::load_unaligned(x), B::load_unaligned(y)).store_unaligned(rem);
        for (std::size_t i = 0; i < B::size; ++i)
        {
            const T expected_mod = std::fmod(x[i], y[i]);
            const T expected_rem = std::remainder(x[i], y[i]);
            if (std::isnan(expected_mod))
                CHECK(std::isnan(mod[i]));
            else
            {
                CHECK_EQ(mod[i], expected_mod);
                CHECK_EQ(std::signbit(mod[i]), std::signbit(expected_mod));
            }
            if (std::isnan(expected_rem))
                CHECK(std::isnan(rem[i]));
            else
            {
                CHECK_EQ(rem[i], expected_rem);
                CHECK_EQ(std::signbit(rem[i]), std::signbit(expected_rem));
            }
        }
    }
#endif
}

namespace
{
    template <class B>
    void check_remainder_backend_contraction()
    {
        using T = typename B::value_type;
        const T expected_mod = std::is_same_v<T, float> ? T(0x1.999996p-4f) : T(0x1.9999999999996p-4);
        const T expected_rem = std::is_same_v<T, float> ? T(-0x1p-26f) : T(-0x1p-54);
        INFO("remainder backend: ", std::string(B::arch_type::name()));
        // The input 0.1 has its exact binary32/binary64 representation. These
        // residuals follow from integer dyadic division, not rounded x/y.
        for (std::size_t position = 0; position <= B::size; ++position)
        {
            for (unsigned signs = 0; signs < 4; ++signs)
            {
                T x[B::size], y[B::size], mod[B::size], rem[B::size];
                for (std::size_t i = 0; i < B::size; ++i)
                {
                    const bool target = position == B::size || i == position;
                    volatile T runtime_x = target ? T(1) : T(13);
                    volatile T runtime_y = target ? T(0.1) : T(3);
                    x[i] = (signs & 1) ? -runtime_x : runtime_x;
                    y[i] = (signs & 2) ? -runtime_y : runtime_y;
                }
                xsimd::fmod(B::load_unaligned(x), B::load_unaligned(y)).store_unaligned(mod);
                xsimd::remainder(B::load_unaligned(x), B::load_unaligned(y)).store_unaligned(rem);
                for (std::size_t i = 0; i < B::size; ++i)
                {
                    const bool target = position == B::size || i == position;
                    const T m = target ? expected_mod : T(1);
                    const T r = target ? expected_rem : T(1);
                    CAPTURE(position);
                    CAPTURE(signs);
                    CAPTURE(i);
                    CHECK_EQ(mod[i], (signs & 1) ? -m : m);
                    CHECK_EQ(rem[i], (signs & 1) ? -r : r);
                }
            }
        }
    }
}

TEST_CASE_TEMPLATE("[remainder contraction default backend]", B, BATCH_FLOAT_TYPES)
{
    check_remainder_backend_contraction<B>();
}

#if XSIMD_WITH_AVX2
TEST_CASE("[remainder contraction explicit avx2 backend]")
{
    check_remainder_backend_contraction<xsimd::batch<float, xsimd::avx2>>();
    check_remainder_backend_contraction<xsimd::batch<double, xsimd::avx2>>();
}
#endif

#if XSIMD_WITH_SSE2
TEST_CASE("[remainder contraction explicit sse2 backend]")
{
    check_remainder_backend_contraction<xsimd::batch<float, xsimd::sse2>>();
    check_remainder_backend_contraction<xsimd::batch<double, xsimd::sse2>>();
}
#endif

namespace
{
    template <class B>
    void check_remainder_half_interval()
    {
        using T = typename B::value_type;
        // An approximate reciprocal can move this true half-integer below
        // the midpoint. Its lower neighboring integer is odd.
        const T magnitude = std::ldexp(T(1), std::numeric_limits<T>::digits - 2) - T(0.5);
        for (unsigned signs = 0; signs < 4; ++signs)
        {
            volatile T runtime_x = (signs & 1) ? -magnitude : magnitude;
            volatile T runtime_y = (signs & 2) ? T(-1) : T(1);
            const B mod = xsimd::fmod(B(runtime_x), B(runtime_y));
            const B rem = xsimd::remainder(B(runtime_x), B(runtime_y));
            INFO("remainder backend: ", std::string(B::arch_type::name()));
            CAPTURE(signs);
            for (std::size_t i = 0; i < B::size; ++i)
            {
                CHECK_EQ(mod.get(i), (signs & 1) ? T(-0.5) : T(0.5));
                CHECK_EQ(rem.get(i), (signs & 1) ? T(0.5) : T(-0.5));
            }
        }
    }
}

TEST_CASE_TEMPLATE("[remainder half interval default backend]", B, BATCH_FLOAT_TYPES)
{
    check_remainder_half_interval<B>();
}

#if XSIMD_WITH_AVX2
TEST_CASE("[remainder half interval explicit avx2 backend]")
{
    check_remainder_half_interval<xsimd::batch<float, xsimd::avx2>>();
    check_remainder_half_interval<xsimd::batch<double, xsimd::avx2>>();
}
#endif

#if !defined(__FAST_MATH__) && !defined(_M_FP_FAST) && defined(FE_TONEAREST) && defined(FE_DOWNWARD) && defined(FE_UPWARD) && defined(FE_TOWARDZERO) && defined(FE_INVALID) && defined(FE_DIVBYZERO)
namespace
{
    template <class B>
    void check_remainder_rounding_and_masks()
    {
        using T = typename B::value_type;
        std::fenv_t saved;
        if (std::fegetenv(&saved) != 0)
            return;
        const T large = std::ldexp(T(1), sizeof(T) == 4 ? 30 : 200);
        const T small = std::ldexp(T(1), sizeof(T) == 4 ? -30 : -200);
        struct example
        {
            T x, y, mod, rem;
        };
        const example cases[] = {
            { T(3), T(2), T(1), T(-1) },
            { T(5), T(2), T(1), T(1) },
            { T(7), T(2), T(1), T(-1) },
            { T(13), T(13), T(0), T(0) },
            { T(-13), T(13), T(-0.0), T(-0.0) },
            { large, small, T(0), T(0) }
        };
        for (int mode : { FE_TONEAREST, FE_DOWNWARD, FE_UPWARD, FE_TOWARDZERO })
        {
            for (const auto& entry : cases)
            {
                if (std::fesetround(mode) != 0)
                {
                    std::fesetenv(&saved);
                    WARN_MESSAGE(false, "floating-point rounding mode is unavailable");
                    continue;
                }
                volatile T runtime_x = entry.x, runtime_y = entry.y;
                B x(runtime_x), y(runtime_y);
                std::feclearexcept(FE_ALL_EXCEPT);
                const B mod = xsimd::fmod(x, y), rem = xsimd::remainder(x, y);
                const int unwanted = std::fetestexcept(FE_INVALID | FE_DIVBYZERO);
                std::fesetenv(&saved);
                CAPTURE(mode);
                INFO("remainder backend: ", std::string(B::arch_type::name()));
                CHECK_EQ(unwanted, 0);
                for (std::size_t i = 0; i < B::size; ++i)
                {
                    CHECK_EQ(mod.get(i), entry.mod);
                    CHECK_EQ(rem.get(i), entry.rem);
                    CHECK_EQ(std::signbit(mod.get(i)), std::signbit(entry.mod));
                    CHECK_EQ(std::signbit(rem.get(i)), std::signbit(entry.rem));
                }
            }
        }
        std::fesetenv(&saved);
    }
}

TEST_CASE_TEMPLATE("[remainder rounding modes and finite masks]", B, BATCH_FLOAT_TYPES)
{
    check_remainder_rounding_and_masks<B>();
}

#if XSIMD_WITH_SSE2
TEST_CASE("[remainder finite masks explicit sse2 backend]")
{
    check_remainder_rounding_and_masks<xsimd::batch<float, xsimd::sse2>>();
    check_remainder_rounding_and_masks<xsimd::batch<double, xsimd::sse2>>();
}
#endif
#endif
#endif
