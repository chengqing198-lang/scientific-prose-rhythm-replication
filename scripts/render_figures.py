"""Rebuild the architecture and six empirical vector plates from the public replication data."""
import argparse
from pathlib import Path
import matplotlib.pyplot as plt
from matplotlib.text import Text
from plate_architecture import save_architecture
import plate_journals as journals
import plate_structure as structure
import plate_transfer as transfer
from plate_density import editing_plate, pretraining_plate

def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=Path("rebuilt_figures"))
    output = parser.parse_args().output
    output.mkdir(parents=True, exist_ok=True)
    save_architecture(output / "Figure_1.pdf")
    recipes = [
        ("2", lambda: journals.attribution_plate(*journals.load_fig1_data())),
        ("3", lambda: journals.editorial_plate(*journals.load_fig2_data())),
        ("4", lambda: editing_plate(structure.load_fig3())),
        ("5", lambda: structure.render_fig4("B", structure.load_fig4())),
        ("6", lambda: transfer.render_fig5("A", transfer.load_fig5())),
        ("S7", lambda: pretraining_plate(transfer.load_pilot())),
    ]
    for number, build in recipes:
        canvas = build()
        for label in canvas.fig.findobj(Text):
            if label.get_visible() and label.get_text().strip():
                label.set_fontsize(max(8.5, label.get_fontsize()))
        canvas.fig.savefig(output / f"Figure_{number}.pdf", facecolor="white", metadata={"CreationDate": None})
        plt.close(canvas.fig)

if __name__ == "__main__":
    main()
