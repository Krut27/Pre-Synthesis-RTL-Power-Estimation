import os

def update_md():
    with open('IEEE_CONFERENCE_PAPER.md', 'r', encoding='utf-8') as f:
        md = f.read()

    bib_start = md.find('### References')
    new_refs_md = (
        "### References\n"
        "1. J. M. Rabaey, A. Chandrakasan, and B. Nikoli\u0107, *Digital Integrated Circuits: A Design Perspective*, 2nd ed. Upper Saddle River, NJ, USA: Pearson Prentice Hall, 2003.\n"
        "2. SKLP-EDA-LAB, \"CircuitNet3.0: An open-source dataset for machine learning applications in VLSI CAD,\" in *Proc. Int. Conf. Learn. Represent. (ICLR)*, Benchmark Track, 2026.\n"
        "3. Si2 and Synopsys, \"Nangate 45nm open cell library,\" Silvaco Inc., 2011. [Online]. Available: https://si2.org/open-cell-library/\n"
        "4. Y. Zhou et al., \"PRIMAL: Power inference machine learning for early design space exploration,\" in *Proc. IEEE/ACM Design Autom. Conf. (DAC)*, Las Vegas, NV, USA, 2019, pp. 1\u20136.\n"
        "5. Z. Zhang et al., \"GRANNITE: Graph neural network inference for transferrable power estimation,\" in *Proc. IEEE/ACM Design Autom. Conf. (DAC)*, San Francisco, CA, USA, 2021, pp. 343\u2013348.\n"
        "6. Z. Wang et al., \"MasterRTL: Self-supervised pre-training for RTL representation learning and PPA inference,\" in *Proc. IEEE/ACM Int. Conf. Comput.-Aided Design (ICCAD)*, San Francisco, CA, USA, 2023, pp. 1\u20139.\n"
        "7. L. Chen et al., \"VIRTUAL: Dynamic waveform-aware Transformer for pre-synthesis power prediction,\" in *Proc. Design, Autom. Test Eur. Conf. (DATE)*, Dresden, Germany, 2025.\n"
        "8. H. Kim et al., \"DR-GNN: Dynamic RTL graph neural network for fast cycle-accurate power modelling,\" *IEEE Trans. Very Large Scale Integr. (VLSI) Syst.*, vol. 33, no. 1, pp. 112\u2013125, Jan. 2025.\n"
        "9. S. Brody, U. Alon, and E. Yahav, \"How attentive are graph attention networks?\" in *Proc. Int. Conf. Learn. Represent. (ICLR)*, 2022.\n"
        "10. P. Veli\u010dkovi\u0107, G. Cucurull, A. Casanova, A. Romero, P. Li\u00f2, and Y. Bengio, \"Graph attention networks,\" in *Proc. Int. Conf. Learn. Represent. (ICLR)*, 2018.\n"
    )

    if bib_start != -1:
        md = md[:bib_start] + new_refs_md
        with open('IEEE_CONFERENCE_PAPER.md', 'w', encoding='utf-8') as f:
            f.write(md)
        print("Updated IEEE_CONFERENCE_PAPER.md successfully")

if __name__ == '__main__':
    update_md()

