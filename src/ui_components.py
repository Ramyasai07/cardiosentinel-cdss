def render_triage_badge(triage_label):
    colors = {
        "URGENT": ("rgba(251,113,133,0.15)", "#fb7185", "#fb7185"),
        "STABLE": ("rgba(251,191,36,0.15)", "#fbbf24", "#fbbf24"),
        "ROUTINE": ("rgba(52,211,153,0.15)", "#34d399", "#34d399"),
    }
    bg, border, text = colors.get(triage_label, colors["ROUTINE"])
    return (
        f"<span style='background:{bg}; border:1px solid {border}; "
        f"color:{text}; padding:3px 10px; border-radius:20px; "
        f"font-size:0.72rem; font-weight:700; letter-spacing:0.06em;'>"
        f"{triage_label}</span>"
    )


def render_stat_box(label, value, color="#f0f6fc"):
    return (
        f"<div class='stat-box'>"
        f"<span class='sb-label'>{label}</span>"
        f"<span class='sb-value' style='color:{color} !important;'>"
        f"{value}</span></div>"
    )


def render_system_status_row(is_audit_on=True, fda_note="FDA 21 CFR Part 11"):
    green = "#34d399"
    amber = "#fbbf24"
    teal = "#2dd4bf"
    return f"""
    <div style='font-size:0.72rem; margin-top:0.5rem;'>
      <div style='color:{green}; margin:3px 0;'>&bull; Model Active</div>
      <div style='color:{green}; margin:3px 0;'>
        &bull; Audit Log: {"ON" if is_audit_on else "OFF"}</div>
      <div style='color:{teal};  margin:3px 0;'>&bull; {fda_note}</div>
      <div style='color:{amber}; margin:3px 0;'>&#9888; For Clinical Use Only</div>
    </div>"""


def render_metric_bar(label, value_pct, color=None):
    fg_style = f"width:{value_pct}%;"
    if color:
        fg_style += f" background:{color};"
    return (
        f"<div class='metric-row'>"
        f"<div class='mr-header'><span class='mr-name'>{label}</span>"
        f"<span class='mr-value'>{value_pct}%</span></div>"
        f"<div class='metric-bar-bg'><div class='metric-bar-fg' style='{fg_style}'></div></div>"
        f"</div>"
    )
