"""KiCad ActionPlugin auto-registration entry point."""
try:
    from .gpuroute_action import GpuRouteAction
    GpuRouteAction().register()
except Exception:
    # Allow importing gpuroute_worker in headless environments without pcbnew/wx
    pass
