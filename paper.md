---
title: '3D Transport-based Morphometry (3D-TBM) for medical image analysis'

tags:
  - Medical Image Analysis
  - Transport-Based Morphometry
  - Optimal Transport
  - 3D Brain Image

authors:
  - name: Hongyu Kan
    orcid: 0009-0001-2806-4888
    affiliation: '1'
  - name: Kristofor Pas
    orcid: 0000-0003-3751-0867
    affiliation: '3'
  - name: Ivan Medri
    orcid: 0000-0003-2419-2193
    affiliation: '1'
  - name: Naqib Sad Pathan
    orcid: 0000-0002-1571-8221
    affiliation: '3'
  - name: Natasha Ironside
    orcid: 0009-0006-3130-5829
    affiliation: '4'
  - name: Shinjini Kundu
    orcid: 0000-0003-4930-1851
    affiliation: '2'
  - name: Gustavo Kunde Rohde
    affiliation: '1'

affiliations:
  - name: George Washington University
    index: 1
  - name: Washington University in St. Louis 
    index: 2
  - name: University of Virginia
    index: 3
  - name: University of Illinois Chicago
    index: 4

date: 7 December 2026
bibliography: paper.bib


---

# Summary

Transport-Based Morphometry (TBM) has emerged as a new framework for extracting physiologically interpretable information from 3D medical images. By embedding images into a transport domain via invertible transformations, TBM facilitates effective classification, regression, and other tasks using transport-domain features. Crucially, the inverse mapping enables the projection of analytic results back into the original image space, allowing researchers to directly interpret clinical features associated with model outputs in a spatially meaningful way. To facilitate broader adoption of TBM in clinical imaging research, we present 3D-TBM, an open source python-based tool designed for morphological analysis of 3D medical images. The framework includes data preprocessing, computation of optimal transport embeddings, and analytical methods such as visualization of main transport directions, together with techniques for discerning discriminating directions and related analysis methods. We also provide comprehensive documentation and practical tutorials to support researchers interested in applying 3D-TBM in their own medical imaging studies. The source code is publicly available through [https://github.com/rohdelab/PyTransKit/tree/master/pytranskit/TBM3D](https://github.com/rohdelab/PyTransKit/tree/master/pytranskit/TBM3D).


# Statement of Need

Three-dimensional (3D) transport-based morphometry (TBM) [@kundu2018discovery;@wang2013linear] has recently emerged as a promising framework for morphological analysis in medical imaging, with applications including the prediction of hematoma expansion[@ironside2025predictive], the study of brain tissue distribution changes associated with cardiorespiratory fitness[@kundu2021investigating], the identification of autism-related endophenotypes[@kundu2024discovering], and among others[@kundu2020enabling;@kundu2019assessing]. The key idea is based on the mathematical principles of optimal mass transport [@villani2008optimal], which is used to embed medical images into a novel mathematical space called the Linear Optimal Transport (LOT) [@wang2013linear] space. In the transport domain, morphological variations can be captured and analyzed in a more direct and linear manner [@kundu2024discovering]. Moreover, since the optimal transport transformation is invertible, the analysis results can be 'mapped back' to the original image space. This property not only enables classification and regression tasks, but also allows visualization of anatomical regions in the original images that are associated with the model outputs, thus providing clinical interpretability.

Despite the significant advantages of 3D TBM in medical image analysis there is currently a lack of user-friendly software readily available for clinical researchers. With the growing interest in optimal transport within clinical research, and medical imaging in particular, an increasing number of researchers are facing difficulties due to the lack of suitable tools. Therefore, providing a user-friendly and accessible framework for 3D TBM has become particularly important.

In this work, we present 3D-TBM, an open source Python-based tool to enable TBM to be applied to 3D medical imaging. 3D-TBM can be used to analyze the relationship between morphological features and given variables. It consists of four steps: data pre-processing; embedding 3D images into the transport domain; using a statistical model for variable analysis, classification, and regression; and visualizing the analysis results. Each module is encapsulated within a dedicated interface and users can flexibly adjust the parameter settings according to their specific needs. 

# State of the field

Although other medical imaging tools offer convenient functionalities for morphological analysis - such as registration, segmentation, and even neural network training - they do not provide tools to perform transport-based morphometry. Advanced Normalization Tools (ANTs) is a C++-based command-line library for high-dimensional biomedical image registration and analysis, enabling the statistical exploration, visualization, and integration of large-scale imaging data across modalities, species, and organ systems [@avants2009advanced]. Extensions of ANTs include ANTsR and ANTsPy, as well as ANTsX, which integrates deep learning methods into the ANTs framework [@tustison2021antsx;@tustison2024antsx]. MONAI is an open-source, community-driven PyTorch-based framework that extends PyTorch for medical imaging, providing specialized architectures, transformations, and utilities to facilitate the development and deployment of healthcare AI models [@cardoso2022monai].
FreeSurfer is a comprehensive neuroimaging analysis suite that quantifies functional, connectional, and structural brain properties, evolving from cortical surface modeling to the automated reconstruction of most macroscopically visible brain structures from T1-weighted images [@fischl2012freesurfer;@dale1999cortical]. SPM is a software package for analyzing brain imaging data sequences, including cross-sectional datasets from multiple cohorts and longitudinal time-series from individual subjects [@friston1994statistical;@penny2011statistical]. AFNI (Analysis of Functional NeuroImages) is a comprehensive software suite composed of C, Python, and R programs, along with shell scripts, designed primarily for analyzing and visualizing various MRI modalities, including anatomical, functional (fMRI), and diffusion-weighted (DW) data[@cox1996afni;@cox1997software]. However, none of these software packages currently provide dedicated tools for TBM analysis.

# Software design

![The workflow of Transport-Based Morphometry (TBM). TBM can be used to analyze the relationship between the morphological features of medical images and given variables. The plot on the right shows how an independent variable (age) can be correlated with a TBM index score, which can be associated with a typical/average white matter morphology (dependent variable). The software automatically identifies associations between aging and white matter changes. The visualized features include white matter tissue atrophy, progressive enlargement of the ventricles and prominence of the sulci, representing volume loss. The advantage of this method is that its findings can be used to generate hypotheses for underlying physical phenomena and corroborated with existing scientific and clinical evidence [@coffey1992quantitative]. Code available at \url{https://github.com/rohdelab/PyTransKit/blob/master/tutorials/IXI_cca.ipynb} \label{fig}](./img.pdf)

The algorithm is based on the work of [@kundu2018discovery] and provides a complete pipeline covering data preprocessing, computing the LOT embedding [@wang2013linear;@kolouri2017optimal;@basu2014detecting], and data analysis. The corresponding components include preprocessing for the calculation of LOT, the LOT computation process [@kundu2018discovery], principal component analysis (PCA) [@jolliffe2016principal], linear discriminant analysis (LDA/PLDA) [@balakrishnama1998linear;@wang2011penalized], canonical correlation analysis (CCA) [@hardoon2004canonical], and visualization of analytical results. \autoref{fig} illustrates the workflow of 3D-TBM for LOT embedding and model-based visualization.

TBM assumes that the data to be mined for information has been pre-processed accordingly (Step 1). For brain images, for example, this assumes that all brains have been segmented (i.e. skull removed), have the same resolution, and are roughly aligned to the same atlas/coordinate system. Denote this 3D medical image dataset as $I_1,...,I_N: R^{h\times w \times d} \to R^+$. Furthermore, denote a reference (in medical imaging typically an atlas) image as $I_0:R^{h\times w \times d} \to R^+$, where $h,w, d$ is the dimension of the 3D medical images and $N$ is the number of 3D medical images. Futhermore, TBM assumes that all images are normalized according to $\sum_x I_i(\textbf{x}) = 1, \ i= 0,...,N$.

Step 2 in the TBM pipeline is to compute the linearized optimal transport (LOT) embedding for each image. This is done by solving the following mathematical minimization problem [@kundu2018discovery]:
\begin{equation}
f^*_i(\textbf{x}) = \arg \min_{f_i} \int |\textbf{x}-f_i(\textbf{x})|^2I_0(\textbf{x})d\textbf{x},\\ s.t.\ det(Df_i(\textbf{x}))
    I_i(f_i(\textbf{x})) = I_0(\textbf{x})
\end{equation}
where $D$ denotes the Jacobian matrix, $f_i : R^3 \to R^3$ is a mass preserving mapping from $I_0$ to $I_i$. Since the transport map is invertible, it can also be regarded as a representation (or embedding) for image $I_i$.


The features (denoted as $f_i$) obtained from the LOT embedding can be utilized for model-based data analysis, including, but not limited to, dimensionality reduction, classification, and regression(Step 3). Correspondingly, the principal components in PCA or the discriminant direction learned by PLDA can be mapped back to the original feature space, which are the optimal transport map features. According to \autoref{eq:inverse}, the optimal transport map of an image can be inverted from the transport domain back to the image domain, thus reconstructing the 3D image(Step 4). This allows us to directly examine the learned data representations in the image domain, thereby enhancing the interpretability of the models:
\begin{equation}
I_{recon}(\mathbf{x}) =  D_{f^{-1}}(\mathbf{x})'I_0( f^{-1}(\mathbf{x}))
\label{eq:inverse}
\end{equation}

where $f^{-1}$ stands for the inverse of deformation field $f$ and $D_{f^{-1}}(\mathbf{x})$ stands for the Jacobian determinant of the inverse deformation field at $\mathbf{x}$.

# Research impact statement

The open source license the software is released under the GNU General Public License (GPL), the tutorial of this project is available on \url{https://github.com/rohdelab/PyTransKit/blob/master/tutorials/17_tutorial_3DTBM.ipynb}. In 2025, PyTransKit recorded 556 clones and 2,820 downloads. 3D-TBM has been applied in scientific research, with published work including studies on hematoma expansion prediction[@ironside2026regional].

# AI usage disclosure

Artificial intelligence (AI) tools were used for grammar checking, code comment refinement, and partial translation of code from MATLAB to Python. All AI-generated outputs were reviewed and verified by the authors, who take full responsibility for the final content.

# Acknowledgements
Authors gratefully acknowledge funding from the ONR (N000142212505) and the NIH (GM130825, U54-CA274499) in contributing to a portion of this work. 
Authors also acknowledge the source of the IXI data: https://brain-development.org/ixi-dataset/ .


# References