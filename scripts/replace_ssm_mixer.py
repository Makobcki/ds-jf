import re

with open("models/modules/ssm_mixer.py") as f:
    content = f.read()

# Remove _block_semiseparable_matmul entirely
content = re.sub(r"    def _block_semiseparable_matmul\([\s\S]*?(?=    def _run_scan)", "", content)

# Modify _run_scan to remove ssd branch
run_scan_new = """    def _run_scan(self, x_flat: torch.Tensor) -> torch.Tensor:
        \"\"\"Helper to run v1 parallel scan.\"\"\"
        b, l1, l2, d = x_flat.shape
        x_batched = x_flat.view(b * l1, l2, d)

        proj = self.x_proj(x_batched)
        dt = self.dt_proj(x_batched)
        out_batched = self._associative_scan_1d(x_batched, dt, self.A_log, proj, proj)

        return out_batched.view(b, l1, l2, d)
"""
content = re.sub(
    r"    def _run_scan\(self, x_flat: torch\.Tensor\) -> torch\.Tensor:[\s\S]*?(?=    def _associative_scan_1d)",
    run_scan_new,
    content,
)

# Modify forward
forward_old = r"        # 3\. Parallel Scans \(Horizontal, Vertical, and optionally Diagonal/Anti-Diagonal\)[\s\S]*?(?=        # Apply gate and output projection)"

forward_new = """        # 3. Parallel Scans (Horizontal, Vertical, and optionally Diagonal/Anti-Diagonal)
        if self.ssm_version == "ssd":
            from kernels.fused_scan_2d import fused_2d_scan
            x_grid = x_conv_out.permute(0, 2, 3, 1).contiguous()
            proj = self.x_proj(x_grid)
            B_proj, C_proj = torch.split(
                proj, [self.n_heads * self.state_dim, self.n_heads * self.state_dim], dim=-1
            )
            B_proj = B_proj.view(batch_size, h, w, self.n_heads, self.state_dim)
            C_proj = C_proj.view(batch_size, h, w, self.n_heads, self.state_dim)
            dt = self.dt_proj(x_grid)
            x_ssm = x_grid.view(batch_size, h, w, self.n_heads, self.head_dim)
            
            fused = fused_2d_scan(x_ssm, dt, self.A_log, B_proj, C_proj)
            fused = fused.view(batch_size, h, w, self.inner_dim)
        else:
            # Horizontal scan: (B, H, W, D) -> sequence length is W
            x_flat_h = x_conv_out.permute(0, 2, 3, 1).contiguous()  # (B, H, W, inner_dim)
            h_out = self._run_scan(x_flat_h)

            # Vertical scan: (B, W, H, D) -> sequence length is H
            x_flat_v = x_conv_out.permute(0, 3, 2, 1).contiguous()  # (B, W, H, inner_dim)
            v_out = self._run_scan(x_flat_v)

            # Diagonal and Anti-Diagonal scans if enabled
            if self.scan_directions == 4:
                # Diagonal scan: Shift left, then scan columns (sequence length is H)
                x_flat_d = (
                    self._shift_grid(x_conv_out, "left").permute(0, 3, 2, 1).contiguous()
                )  # (B, W, H, inner_dim)
                d_out_flat = self._run_scan(x_flat_d)
                d_out_grid = d_out_flat.permute(0, 3, 2, 1).contiguous()  # (B, C, H, W)
                d_out = (
                    self._unshift_grid(d_out_grid, "left").permute(0, 2, 3, 1).contiguous()
                )  # (B, H, W, C)

                # Anti-Diagonal scan: Shift right, then scan columns (sequence length is H)
                x_flat_ad = (
                    self._shift_grid(x_conv_out, "right").permute(0, 3, 2, 1).contiguous()
                )  # (B, W, H, inner_dim)
                ad_out_flat = self._run_scan(x_flat_ad)
                ad_out_grid = ad_out_flat.permute(0, 3, 2, 1).contiguous()  # (B, C, H, W)
                ad_out = (
                    self._unshift_grid(ad_out_grid, "right").permute(0, 2, 3, 1).contiguous()
                )  # (B, H, W, C)

            # 4. Combine scans based on routing weights
            if routing_weights is not None:
                num_routes = routing_weights.shape[-1]
                if num_routes == 4 and self.scan_directions == 4:
                    h_out = h_out * routing_weights[:, 0].view(-1, 1, 1, 1)
                    v_out = v_out.permute(0, 2, 1, 3).contiguous() * routing_weights[:, 1].view(
                        -1, 1, 1, 1
                    )
                    d_out = d_out * routing_weights[:, 2].view(-1, 1, 1, 1)
                    ad_out = ad_out * routing_weights[:, 3].view(-1, 1, 1, 1)
                    fused = h_out + v_out + d_out + ad_out
                else:
                    # Fallback if routing weights has fewer routes
                    h_out = h_out * routing_weights[:, 0].view(-1, 1, 1, 1)
                    v_out = v_out.permute(0, 2, 1, 3).contiguous() * routing_weights[:, 1].view(
                        -1, 1, 1, 1
                    )
                    fused = h_out + v_out
                    if self.scan_directions == 4:
                        fused = fused + d_out + ad_out
            else:
                if self.scan_directions == 4:
                    fused = h_out + v_out.permute(0, 2, 1, 3).contiguous() + d_out + ad_out
                else:
                    fused = h_out + v_out.permute(0, 2, 1, 3).contiguous()

"""
content = re.sub(forward_old, forward_new, content)

with open("models/modules/ssm_mixer.py", "w") as f:
    f.write(content)
