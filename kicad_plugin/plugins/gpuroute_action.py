"""KiCad ActionPlugin entry point and wxPython dialog for gpuroute (KiCad 7/8/9)."""
import os
import shutil

import pcbnew
import wx

from .gpuroute_worker import (
    apply_solution_in_place,
    load_config,
    run_board_session,
    save_config,
)


class GpuRouteDialog(wx.Dialog):
    def __init__(self, parent, board):
        super().__init__(parent, title='gpuroute — GPU PCB Autorouter',
                         style=wx.DEFAULT_DIALOG_STYLE | wx.RESIZE_BORDER)
        self.board = board
        self.runner = None
        self.solution = None
        self.cfg = load_config()
        self._build_ui()
        self.SetMinSize((540, 520))
        self.Fit()
        self.CenterOnParent()

    def _build_ui(self):
        root = wx.BoxSizer(wx.VERTICAL)
        grid = wx.FlexGridSizer(cols=2, vgap=6, hgap=10)
        grid.AddGrowableCol(1, 1)

        # Preset
        grid.Add(wx.StaticText(self, label='Preset:'), 0, wx.ALIGN_CENTER_VERTICAL)
        self.cb_preset = wx.Choice(self, choices=['balanced', 'fast', 'quality', 'single-sided'])
        self.cb_preset.SetStringSelection(self.cfg.get('preset', 'balanced'))
        grid.Add(self.cb_preset, 1, wx.EXPAND)

        # Backend
        grid.Add(wx.StaticText(self, label='Backend:'), 0, wx.ALIGN_CENTER_VERTICAL)
        self.cb_backend = wx.Choice(self, choices=['auto', 'cuda', 'hip', 'cpu'])
        self.cb_backend.SetStringSelection(self.cfg.get('backend', 'auto'))
        grid.Add(self.cb_backend, 1, wx.EXPAND)

        # Grid pitch & CPU threads
        grid.Add(wx.StaticText(self, label='Grid pitch (mm):'), 0, wx.ALIGN_CENTER_VERTICAL)
        self.txt_pitch = wx.TextCtrl(self, value=str(self.cfg.get('pitch', '0.05')))
        grid.Add(self.txt_pitch, 1, wx.EXPAND)

        grid.Add(wx.StaticText(self, label='CPU threads:'), 0, wx.ALIGN_CENTER_VERTICAL)
        self.sp_threads = wx.SpinCtrl(self, min=1, max=64, initial=int(self.cfg.get('threads', 4)))
        grid.Add(self.sp_threads, 1, wx.EXPAND)

        # Unlocked tracks mode
        grid.Add(wx.StaticText(self, label='Existing unlocked tracks:'), 0, wx.ALIGN_CENTER_VERTICAL)
        self.cb_unlocked = wx.Choice(self, choices=[
            'Keep existing tracks fixed',
            'Reroute unlocked tracks (preserve locked)',
            'Optimize unlocked tracks only',
        ])
        self.cb_unlocked.SetSelection(int(self.cfg.get('unlocked_idx', 0)))
        grid.Add(self.cb_unlocked, 1, wx.EXPAND)

        # Selective net / netclass filter
        grid.Add(wx.StaticText(self, label='Only nets (globs, comma-sep):'), 0, wx.ALIGN_CENTER_VERTICAL)
        self.txt_nets = wx.TextCtrl(self, value='')
        self.txt_nets.SetHint('optional, e.g. SPI_*,/CLK')
        grid.Add(self.txt_nets, 1, wx.EXPAND)

        grid.Add(wx.StaticText(self, label='Only netclasses (comma-sep):'), 0, wx.ALIGN_CENTER_VERTICAL)
        self.txt_nc = wx.TextCtrl(self, value='')
        self.txt_nc.SetHint('optional, e.g. Default,Power')
        grid.Add(self.txt_nc, 1, wx.EXPAND)

        # Python executable override (optional)
        grid.Add(wx.StaticText(self, label='Python path (optional):'), 0, wx.ALIGN_CENTER_VERTICAL)
        self.txt_py = wx.TextCtrl(self, value=self.cfg.get('python_path', ''))
        self.txt_py.SetHint('auto-detect gpuroute environment')
        grid.Add(self.txt_py, 1, wx.EXPAND)

        root.Add(grid, 0, wx.ALL | wx.EXPAND, 10)

        # Signal copper layer checkboxes
        layer_box = wx.StaticBoxSizer(wx.HORIZONTAL, self, 'Enabled Routing Layers')
        self.layer_cbs = {}
        for l_id in self.board.GetEnabledLayers().CuStack():
            if self.board.GetLayerType(l_id) == pcbnew.LT_POWER:
                continue
            lname = self.board.GetLayerName(l_id)
            cb = wx.CheckBox(self, label=lname)
            cb.SetValue(True)
            self.layer_cbs[lname] = cb
            layer_box.Add(cb, 0, wx.ALL, 4)
        root.Add(layer_box, 0, wx.LEFT | wx.RIGHT | wx.EXPAND, 10)

        # Options row
        opt_row = wx.WrapSizer(wx.HORIZONTAL)
        self.chk_autopour = wx.CheckBox(self, label='Auto-detect copper pours')
        self.chk_autopour.SetValue(bool(self.cfg.get('auto_pour', True)))
        self.chk_best = wx.CheckBox(self, label='Best-effort (0-conflict partial)')
        self.chk_best.SetValue(bool(self.cfg.get('best_effort', True)))
        self.chk_novias = wx.CheckBox(self, label='Forbid vias')
        self.chk_novias.SetValue(False)
        self.chk_refill = wx.CheckBox(self, label='Refill zones on apply')
        self.chk_refill.SetValue(bool(self.cfg.get('refill_zones', True)))
        for c in (self.chk_autopour, self.chk_best, self.chk_novias, self.chk_refill):
            opt_row.Add(c, 0, wx.ALL, 4)
        root.Add(opt_row, 0, wx.LEFT | wx.RIGHT | wx.TOP | wx.EXPAND, 10)

        # Progress bar + status
        self.lbl_status = wx.StaticText(self, label='Ready.')
        root.Add(self.lbl_status, 0, wx.LEFT | wx.RIGHT | wx.TOP | wx.EXPAND, 10)
        self.gauge = wx.Gauge(self, range=100)
        root.Add(self.gauge, 0, wx.LEFT | wx.RIGHT | wx.TOP | wx.EXPAND, 10)

        # Log output
        self.txt_log = wx.TextCtrl(self, style=wx.TE_MULTILINE | wx.TE_READONLY | wx.HSCROLL, size=(-1, 150))
        root.Add(self.txt_log, 1, wx.ALL | wx.EXPAND, 10)

        # Action buttons
        btns = wx.BoxSizer(wx.HORIZONTAL)
        self.btn_run = wx.Button(self, label='Route Board')
        self.btn_stop = wx.Button(self, label='Stop && Keep Best')
        self.btn_stop.Enable(False)
        self.btn_apply = wx.Button(self, label='Apply to Board')
        self.btn_apply.Enable(False)
        self.btn_close = wx.Button(self, wx.ID_CLOSE, label='Close')
        btns.Add(self.btn_run, 0, wx.RIGHT, 6)
        btns.Add(self.btn_stop, 0, wx.RIGHT, 6)
        btns.Add(self.btn_apply, 0, wx.RIGHT, 6)
        btns.AddStretchSpacer()
        btns.Add(self.btn_close, 0)
        root.Add(btns, 0, wx.LEFT | wx.RIGHT | wx.BOTTOM | wx.EXPAND, 10)

        self.btn_run.Bind(wx.EVT_BUTTON, self._on_run)
        self.btn_stop.Bind(wx.EVT_BUTTON, self._on_stop)
        self.btn_apply.Bind(wx.EVT_BUTTON, self._on_apply)
        self.btn_close.Bind(wx.EVT_BUTTON, self._on_close)
        self.Bind(wx.EVT_CLOSE, self._on_close)
        self.SetSizer(root)

    def _collect_opts(self):
        idx = self.cb_unlocked.GetSelection()
        mode = ('keep', 'reroute', 'optimize')[idx if 0 <= idx < 3 else 0]
        dis = [name for name, cb in self.layer_cbs.items() if not cb.GetValue()]
        only_nets = [s.strip() for s in self.txt_nets.GetValue().split(',') if s.strip()]
        only_nc = [s.strip() for s in self.txt_nc.GetValue().split(',') if s.strip()]
        return dict(
            preset=self.cb_preset.GetStringSelection(),
            backend=self.cb_backend.GetStringSelection(),
            pitch=self.txt_pitch.GetValue().strip() or '0.05',
            threads=self.sp_threads.GetValue(),
            unlocked_mode=mode,
            unlocked_idx=idx,
            disable_layers=dis,
            only_nets=only_nets,
            only_netclasses=only_nc,
            auto_pour=self.chk_autopour.GetValue(),
            best_effort=self.chk_best.GetValue(),
            no_vias=self.chk_novias.GetValue(),
            refill_zones=self.chk_refill.GetValue(),
            python_path=self.txt_py.GetValue().strip() or None,
        )

    def _append_log(self, text):
        self.txt_log.AppendText(text + '\n')

    def _on_run(self, _evt):
        opts = self._collect_opts()
        save_config({k: opts[k] for k in ('preset', 'backend', 'pitch', 'threads', 'unlocked_idx',
                                          'auto_pour', 'best_effort', 'refill_zones', 'python_path')})
        self.solution = None
        self.txt_log.Clear()
        self.gauge.SetValue(0)
        self.lbl_status.SetLabel('Exporting board and starting gpuroute...')
        self.btn_run.Enable(False)
        self.btn_apply.Enable(False)
        self.btn_stop.Enable(True)
        try:
            self.runner = run_board_session(
                self.board, opts,
                on_log=lambda s: wx.CallAfter(self._append_log, s),
                on_progress=lambda ev: wx.CallAfter(self._on_progress, ev),
                on_done=lambda rc, sol: wx.CallAfter(self._on_done, rc, sol),
            )
        except Exception as exc:
            self._append_log(f'ERROR: {exc}')
            self.lbl_status.SetLabel('Failed to start gpuroute.')
            self.btn_run.Enable(True)
            self.btn_stop.Enable(False)

    def _on_progress(self, ev):
        stage = ev.get('stage', '')
        if stage == 'negotiate':
            it = int(ev.get('iter', 0))
            mx = max(1, int(ev.get('max_iter', 100)))
            cn = int(ev.get('conflict_nets', 0))
            pct = min(75, int(75 * it / mx)) if cn > 0 else 75
            self.gauge.SetValue(pct)
            self.lbl_status.SetLabel(f'Negotiation iter {it}/{mx} — {cn} conflicting nets')
        elif stage == 'cleanup':
            self.gauge.SetValue(80)
            self.lbl_status.SetLabel('Cleaning up detours...')
        elif stage == 'smooth':
            self.gauge.SetValue(85)
            self.lbl_status.SetLabel('Smoothing octilinear geometry...')
        elif stage == 'polish':
            ps = int(ev.get('pass_num', 1))
            pp = max(1, int(ev.get('polish_passes', 1)))
            self.gauge.SetValue(min(98, 85 + int(13 * ps / pp)))
            self.lbl_status.SetLabel(f'Direction-aware polish pass {ps}/{pp}...')

    def _on_stop(self, _evt):
        if self.runner is not None:
            self.lbl_status.SetLabel('Stopping — finalizing best conflict-free solution...')
            self.btn_stop.Enable(False)
            self.runner.request_stop()

    def _on_done(self, rc, sol):
        self.btn_run.Enable(True)
        self.btn_stop.Enable(False)
        if self.runner is not None and getattr(self.runner, 'tmpdir', None):
            shutil.rmtree(self.runner.tmpdir, ignore_errors=True)
        self.solution = sol
        if sol is not None:
            self.gauge.SetValue(100)
            nt, nv = len(sol.get('tracks', [])), len(sol.get('vias', []))
            nu, nc = len(sol.get('unrouted', [])), len(sol.get('conflicts', {}))
            self.lbl_status.SetLabel(f'Done: {nt} tracks, {nv} vias, {nu} unrouted, {nc} conflicts.')
            self.btn_apply.Enable(True)
        else:
            self.lbl_status.SetLabel(f'gpuroute exited with code {rc} (no solution written).')

    def _on_apply(self, _evt):
        if not self.solution:
            return
        idx = self.cb_unlocked.GetSelection()
        replace_unlocked = idx in (1, 2)
        res = apply_solution_in_place(
            self.board, self.solution,
            replace_unlocked=replace_unlocked,
            refill_zones=self.chk_refill.GetValue(),
        )
        pcbnew.Refresh()
        self._append_log(
            f"Applied to board: -{res['removed']} unlocked, +{res['tracks']} tracks, +{res['vias']} vias"
            + (f" (missing nets: {res['missing']})" if res['missing'] else '')
        )
        self.lbl_status.SetLabel('Applied to open KiCad board (use Ctrl+Z to undo).')
        self.btn_apply.Enable(False)

    def _on_close(self, _evt):
        if self.runner is not None:
            self.runner.request_stop()
        self.EndModal(wx.ID_CLOSE)


class GpuRouteAction(pcbnew.ActionPlugin):
    def defaults(self):
        self.name = 'Route with gpuroute'
        self.category = 'Autorouter'
        self.description = 'Route the open PCB using gpuroute (CUDA / HIP / CPU)'
        self.show_toolbar_button = True
        icon = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), 'resources', 'icon.png')
        if os.path.exists(icon):
            self.icon_file_name = icon

    def Run(self):
        board = pcbnew.GetBoard()
        if board is None:
            wx.MessageBox('No active board loaded.', 'gpuroute', wx.OK | wx.ICON_ERROR)
            return
        parent = wx.GetTopLevelWindows()[0] if wx.GetTopLevelWindows() else None
        dlg = GpuRouteDialog(parent, board)
        dlg.ShowModal()
        dlg.Destroy()
