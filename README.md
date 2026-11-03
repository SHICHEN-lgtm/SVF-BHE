# SVF-BHE
SVF-BHE : A Semantic-Visual Fusion Model for Urban Building Height Estimation via fusing POI data and Multi-Source Remote Sensing Imagery
A. Overall Architecture of the ProposedModel
Theoverallarchitectureof theproposedSVF-BHEmodel,as
illustrated inFig. 4, adopts anEncoder-Decoder framework
inbuildingheight estimation. The encoder is composedof
theConvFeatureExtractor (CFE)andMambaGlob-Context
Extractor (MGCE),wherewe employ theCFEmodule for
shallowfeature extraction and theMGCE for deep feature
extraction, and these twomodules process the three input
modalities, namelySentinel-1, Sentinel-2, andspatiallycon
tinuoussemanticinformationofPOIs(FS1
0 ,FS2
0 ,andFPOI
0 ).
Thesemodulesextractmulti-level shallowanddeepfeatures
togenerate four-scale featuremaps for eachmodality(FS1
i ,
FS2
i , FPOI
i (i =1,2,3,4)). Subsequently, theMulti-scale
FeatureBoostingModule(MSBM)performs independenten
hancement on themulti-level features of eachmodality to
produceenhancedfeatures(FS1
i )′,(FS2
i )′,and(FPOI
i )′ (i=
1,2,3,4). TheTri-Modal Feature FusionModule (TMFM)
then fuses the enhanced features fromdifferent modalities
at thecorrespondingscale togenerate integratedmulti-scale
fusedfeaturesF′
i (i=1,2,3,4).Finally, theDecoderdecodes
the fused features throughmulti-scale concatenation, skip
connections, upsampling, and downsampling operations to
obtainthehigh-resolutionestimatedbuildingheight.
