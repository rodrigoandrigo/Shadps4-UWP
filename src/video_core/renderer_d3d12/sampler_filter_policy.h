#pragma once

namespace D3D12::SamplerFilterPolicy {
template <typename MipFilter>
[[nodiscard]] constexpr bool UsesPointMip(MipFilter filter) noexcept {
    return filter == MipFilter::None || filter == MipFilter::Point;
}

template <typename MipFilter>
[[nodiscard]] constexpr bool UseAnisotropicPointMip(bool anisotropic, bool capability_supported,
                                                    MipFilter mip_filter) noexcept {
    return anisotropic && capability_supported && UsesPointMip(mip_filter);
}

template <typename MipFilter>
[[nodiscard]] constexpr bool RequiresAnisotropicPointMipLowering(bool manual_anisotropic_path,
                                                                 bool capability_supported,
                                                                 MipFilter mip_filter) noexcept {
    return manual_anisotropic_path && !capability_supported && UsesPointMip(mip_filter);
}

template <typename MipFilter>
[[nodiscard]] constexpr bool
RequiresAnisotropicLowering(bool manual_anisotropic_path, bool spatial_point_filter,
                            bool point_mip_capability_supported, MipFilter mip_filter) noexcept {
    return manual_anisotropic_path &&
           (spatial_point_filter ||
            RequiresAnisotropicPointMipLowering(true, point_mip_capability_supported, mip_filter));
}
} // namespace D3D12::SamplerFilterPolicy
