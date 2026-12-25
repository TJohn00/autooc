# AutoOC

Finds the highest stable core clock for your NVIDIA GPU inside a power budget you choose.
Built for and checked against an RTX 3080. It refuses to run if the curve layout looks different.

> **Use at your own risk.** Finding a limit means crossing it: expect driver resets, and rarely a full PC
> freeze. Save your work first.

## Needs

- Windows, one NVIDIA GPU, admin rights. Tested only on an RTX 3080 with driver 621.47.
- Python 3 with NumPy: `pip install numpy`
- MSI Afterburner is optional, for saving the result as a profile.

## Example (RTX 3080, 280 W limit)

| | Stock at 280 W | Tuned |
|---|---|---|
| Real core clock, warm | ~1740 MHz | ~1800 MHz |
| Power | 279 W | 279 W |

Measured with the built-in compute load, not in games.

## Use

1. Save your work. Close games and browsers. MSI Afterburner is closed for you.
2. Double-click `AutoOC.cmd`, accept the admin prompt, enter your watts (for example `280`), type `YES`.
3. Wait roughly 10-20 minutes. The screen may go black briefly while it finds the limit.
4. Play your heaviest game for an evening. If it's fine, close Afterburner and run, as admin:
   `python autooc.py save-profile 4`

Other commands: `status`, `apply` (after a reboot), `stock`. Useful options for `tune`:
`--margin 45` (more reserve), `--validate 30` (longer final check), `--max-mv 900`.

### More commands (as admin)

- `sweep 300 260 220`: tunes several wattages and compares them.
- `push 280`: memory and core to the edge, with no reserve. Saves to Afterburner slot 5. `--deep` runs a
  second pass that also tries lower voltages. Pause Wallpaper Engine and similar programs first.

## How it works

1. Sets the power limit to your target, then runs a control test at stock. If that fails, it stops.
2. Finds the highest voltage point that stays under the target.
3. Raises the clock 15 MHz at a time. The first wrong answer or hang ends the climb.
4. Takes 30 MHz off, checks for 5 minutes, then checks the lower part of the curve too.

## Safety

- Never writes to the VBIOS, never adds voltage, never raises the power limit above default.
  Everything it sets is gone after a reboot.
- Stops at 80 C core, 98 C hotspot, 100 C memory, or if the GPU's own protection triggers.
- Ctrl+C, an error, a crash or a closed window restores the settings you had before.
- If the PC freezes, the setting being tested is remembered in `state/journal.json` and avoided
  next time. Delete that file to forget old failures.
- After a GPU reset it restores your settings, then continues below the failed clock. It gives up after 3 resets.
- A reset can leave the card stuck in slow mode. The tool notices and restarts the GPU device (short black
  screen). If that fails, restart the PC and run `python autooc.py tune 280 --resume` as admin.

## Limits

- The load is compute only. Games also use ray tracing, video and texture units, so a pass here
  is a good sign, not proof. If a game crashes, tune again with a larger `--margin`.
- Power depends on the game. The driver holds the card at about your target in any case; brief spikes can exceed it.
- Memory is only overclocked by `push`. The curve calls are undocumented, so a driver update could break them.

Tests (never touch the real GPU): `python -m unittest`

## Credits

NVAPI structure layouts come from [nvapi-rs](https://github.com/arcnmx/nvapi-rs).

## License

MIT
