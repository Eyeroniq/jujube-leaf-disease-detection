# Citations

## Data

- **Images.** Anik, S.I., Dip, A.T., Ahamed, M.A., Rahman, K.M.N., Jahin, R. (2026). *Jujube Leaf Disease and Health Image Dataset: Anthracnose, Powdery Mildew, Insect Damage, Yellowing, and Healthy Classes.* Mendeley Data, V4. doi:10.17632/yxmf3cd865.4. License CC BY 4.0. File used: `Jujubi Dataset with Verification.zip` (SHA-256 `06b65b46937d96f5970933dc5ca1656f25a6fa00caaedd9a6d41cbd30bf9eda5`), downloaded 2026-11-26.
- **Weather.** "The data was obtained from the National Aeronautics and Space Administration (NASA) Langley Research Center (LaRC) Prediction of Worldwide Energy Resource (POWER) Project funded through the NASA Earth Science Division." POWER Daily API and POWER Hourly API, access dates recorded in Part 3.

## Weather–disease evidence

- More, P.E., Walunj, A.R., Deore, S.B., Joshi, V.R. (2022). Effect of meteorological variables on powdery mildew disease intensity of ber at Rahuri, Maharashtra. *J. Agrometeorol.* 24(2):211–213. doi:10.54386/jam.v24i2.384 (CC BY 4.0). PDF downloaded 2026-11-26 from journal.agrimetassociation.org (SHA-256 `1f32743f1a184c111c9ff2bfce602de2715ef05d87ac6e53f8a4f0a1bc0d0fdb`); Fig. 1 re-digitised by us.
- Kumar, A., Solanki, K.R., Singh, R. (2000). Effect of rainfall on incidence of powdery mildew in ber. *Annals of Arid Zone* 39(1):89–92. doi:10.56093/aaz.v39i1.65896.
- Nuangmek, W. et al. (2025). Fungal pathogens causing postharvest anthracnose and fruit rot in Indian jujube (*Z. mauritiana*) from northern Thailand. *Front. Plant Sci.* 16:1634557. doi:10.3389/fpls.2025.1634557.
- Salotti, I., Ji, T., Rossi, V. (2022). Temperature requirements of *Colletotrichum* spp. belonging to different clades. *Front. Plant Sci.* 13:953760. doi:10.3389/fpls.2022.953760.
- Clifford, S.C., Arndt, S.K., Popp, M., Jones, H.G. (2002). Mucilages and polysaccharides in *Ziziphus* species (Rhamnaceae): localization, composition and physiological roles during drought-stress. *J. Exp. Bot.* 53(366):131–138. doi:10.1093/jexbot/53.366.131. (Drought-stressed *Z. mauritiana* defoliate; potted trees, glasshouse.)
- Song, Y., Kim, C.-W., Kweon, H., Yoon, K.K., Shim, Y.-J., Lee, U., Lee, K.C. (2023). Effects of drought stress on the growth and physiological characteristics of grafted *Ziziphus jujuba* var. *inermis* under RCP 6.0 climate change scenarios. *Hortic. Sci. Technol.* 41(1):11–26. doi:10.7235/HORT.20230002. (Drought lowered leaf chlorophyll; growth chamber.)
- Zhou, S. et al. (2026). Exogenous ABA combined with cytokinin enhances drought resistance in *Ziziphus jujuba* Mill. var. *spinosa* by regulating xylem development and zeatin signaling pathway. *Front. Plant Sci.* 17:1901882. doi:10.3389/fpls.2026.1901882. (Leaf yellowing described in drought-stressed seedlings.)
- Yan, W., Hunt, L.A. (1999). An equation for modelling the temperature response of plants using only the cardinal temperatures. *Annals of Botany* 84:607–614. (Citation to be verified.)

## Models and methods

- Radford, A. et al. (2021). Learning transferable visual models from natural language supervision. *ICML* (CLIP). Weights: OpenAI ViT-B/32 via open_clip.
- Tan, M., Le, Q.V. (2019). EfficientNet. *ICML*. · Howard, A. et al. (2019). Searching for MobileNetV3. *ICCV*. · He, K. et al. (2016). Deep residual learning. *CVPR*. · Huang, G. et al. (2017). Densely connected convolutional networks. *CVPR*. · Dosovitskiy, A. et al. (2021). An image is worth 16×16 words. *ICLR*.
- Pretrained weights loaded via timm (Wightman, R., PyTorch Image Models): `efficientnet_b0.ra_in1k`, `mobilenetv3_large_100.ra_in1k`, `resnet50.tv_in1k`, `densenet121.tv_in1k`, `vit_base_patch16_224.augreg2_in21k_ft_in1k`.
- Selvaraju, R.R. et al. (2017). Grad-CAM. *ICCV*. Implementation: `grad-cam` (pytorch-grad-cam).
- Guo, C. et al. (2017). On calibration of modern neural networks. *ICML* (temperature scaling, ECE).
- McNemar, Q. (1947). *Psychometrika* 12:153–157.
- Wang, X., Liu, J. (2026). AgriMM. *Plant Methods* 22:30. doi:10.1186/s13007-026-01521-w (leakage example, report G4).
