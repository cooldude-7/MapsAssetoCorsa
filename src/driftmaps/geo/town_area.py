"""The ground within about 75 m of the roads of Oakville and Burlington, Ontario: where
`driftmaps.app.ahead` downloads everything once, so that builds there don't wait.

Made from OpenStreetMap (both towns' boundaries and their roads but driveways and parking
aisles, 2026-12-29; (c) OpenStreetMap contributors, ODbL 1.0), simplified to 25 m. The lake and
land without roads are left out.
"""

from __future__ import annotations

import base64
import json
import zlib
from functools import cache

import numpy as np
import shapely

__all__ = ["AREA_NAME", "near_roads"]

AREA_NAME = "Oakville and Burlington"
_ORIGIN = (-79.76, 43.40)


@cache
def near_roads() -> shapely.Geometry:
    """The area as lon/lat polygons."""
    shells: list[tuple[np.ndarray, list[np.ndarray]]] = []
    for hole, *steps in json.loads(zlib.decompress(base64.b85decode("".join(_RINGS)))):
        ring = np.cumsum(np.reshape(steps, (-1, 2)), axis=0) * 1e-4 + _ORIGIN
        if hole:
            shells[-1][1].append(ring)
        else:
            shells.append((ring, []))
    return shapely.union_all([shapely.Polygon(a, b).buffer(0) for a, b in shells])


# Rings of (lon, lat) steps in 1e-4 degrees, each led by 1 for a hole in the ring before it.
_RINGS = (
    "c-mE42aY5+4E&H9P!4Y~{QqxQ6{uOm=iA#EwF1RZEVBRkC#SERlT+C{m6A$MEtP(MO(Tt-`b^(UrQ!?xY3aLPuC!9C"
    "sn^s_YMnzGMx9jd11+7E_DTHcelSv-9DnfV4aR%}qX%ZJCEbyC*%2eS8_oA|p4#q|{SNzf+Ns@V4)$6(nlml@^I+h2"
    "?zH!>Qtt`(UEvP@&hQELJ#|jC;^$qk-k}9s`mn8y=hhuJ?v}YUwpKXjSMM};Sq!}oEll>^t=&bi&^^TcgIOTBc13zP"
    "!TpH4#UMUivyON-lq<iz2f4?(BL^42kD>iwjVtfe3U`fdLgp<eJqh{XA?(CIbiRfUPMY@*q;|jgb4B;;_bdg2HsqEm"
    "@PkM8y}dj2)rz^fg*%X649LDxG49bTp5*y6E)b6|NN?h?*&vC5PwxZw0@lPXp;`x*RV3MrA=_7c=Ny>uU@_d|$4jNy"
    "s}2Ws?f8V-hA4XBqgcIh+#Pc6j9W6GEOF0R{ysShRRtQtn;H<rHxBlG=h47T5f&bDB+B_dfDyPaK6UQL>&gSBFpfk%"
    "xsA$g7Ca~Yy@H+`u&HGeb|ZDTS9ou7UV&l_3iawWuBs#*s6v<T<FX=MnY5=TZTg=7UesDxjwXEYGzQ$gR;qKQNyB(#"
    "R^u+EI~!rwi&9<`8TT<J#YW4ZDM1q<v1`}31sEc(0)mWLfA_n2sg?HJ)3HaP$>GoaHA^7|1jXH4>2+!o<v+0ps<BMF"
    "#}=p#R0COBlLlgbjJV>Y3Tz(6d(*v?Z5x7xG(I!2qI41R!O~V|?q^7Yjvtw{IaoUsu0sed6s3ed!KA+V)OPseExm;y"
    "f7DuhO^f%)BAv$s+3HS{<LFksv>k~wv}#T{ju@`*ppmm^;t-wPgjOt6x8mJMKwPzj7DyxXr9F@SZ%^vH28o%fg-Nnj"
    "$l8$BD_Lun<cH`lC)EG5f_?4JR=kJ=sq@Ma@LIfwt*Hl{pftF}jm7`n4l<_udyXX!Ueg~XX|d1v=SeYC4|BIW)CUuI"
    "8tWJ~TxT4*{VrxcC9z~ElP;;zXT`o6M<1-6|6KBtVc=f3Zc5SW8<LVX)?Qemw{78}mu6T`h4|=}QcLCbAJL7UL#8(I"
    "W9`OkNi{GLB07Aqmu3{S;<wa%0y$9mV?Jz;Szajn`qr3jIn6l6^c>#1b#7bc63_H>#geebYc2kZakL$+CtJfY=wH7n"
    "6oX@wx8QijU;#?U>w4?x-VqPw;t&fk_|7$SjAkEKwYGe!Y^}eAWTc;>SCh3ve#2MM9~6)p$Wak`6h=W?nQlei>1k7b"
    "eyB)DaTV(s+VW6et*<UT(Xq$N$rf_La6SeQe!JtBPOYy!1V@djbl~=G)-yfPB@Fq1(i{mE0SiP`2!5b1*I7?N5aU9+"
    "AOOI_Q3Ns+?4rxXeco;0zq?}!WdWHaxNF%$0i2P!a4W=0_a}Bggmot4G0+bYD?cs-QarSz*Uz7$^3H`;=wrw4mr!Ht"
    "e*d{iLBIZdW+6gtLvDb04UrmB9YPTo#x$t(U=S)gti)c3*WooeC$~M5Ocdguf-qE3z<1&cC>?%uPeyz%XZ5a#x-$u5"
    "c~)f$i{j`{FN*GvK{{jE5~zx*zKre(1q2xtX%#c))5Bu0Z6h;CmMII*Rry7Q^S~-ZY~`c~#<GPfH+OhWE+7f}dMjZW"
    "cFvK+PuK(E$94OSFfL5WQ3pqm9wE8uffwktjbj%l{|41u(YG`kVvkz~R@n(Sm<nI{1A}+!ju&!=z=a6rP*VjE;zPzc"
    "LkWWy`NoDAUZre};I?h5$#7<r1qhL|Bsn#i8-Z%YGO+$8A6}JoePcmH*$);YZz=bPRH)=oNvZotj`RWxTj8G`4EJ;a"
    "aJTd6M*i2y4d!7C@WjxZa!|3Ac-{xLFsY!=0_f}B{3qnqyZmW+5s!aE)2>Yn+B^{`g|c{&w0t`!IU34B5hHSBd&wp3"
    "JhUrXCT)hUA(EU1Y-vcm<vFf5tB&xvlx95fJj|q9qr;Qeb<ojWG?_BI83l3=3hB%j1{#+LII)xn-rtm#OY1%*G<Rvj"
    "uu1I*Z0U&7jYOLhruKsW7R((~ohwINhc)(hsv!hchr#5OUT#H|9`FKQrP4u_`O^S<E+#n4djC!TK+~>LZAg^%r!<_&"
    "hsl8v=?GJ8#vSg|5x6W(Q*OxLn_Gv4GbLx1MZMU@F^z-IzBYQ5s|t%XhYMZ3Zlq}Q)2Ja3EDoUcG9q6&wDeMJzY5`!"
    "gK>a{AEcFAQ3kU<hC_!n@Yc|Lv-im;LyyU<v5*IWE+Je{lMst&^GekFUvFcS9|6c%F9)Po+@fK30i5?Ck?ZD0*1f8|"
    "l}DE@VTs@=&9S*sgN@?Ep@`JziV)|ah>{4ih&?#_=B3^nGy(@Uu}Bt84#PDv!?*+r4E~CD#RrsRl;+qExk>g~Xm)t|"
    "d*iUlyI2>y^{ALqgVR~c^9eJHt<6GFoGgft;aM{tTl8fN$BhidctTV%t1V0zXp?WOwwr74g^ZLU2cxg`E-7f%_414^"
    ")fzSth|QODwPj?1+pcX+@*A7j=M#0t^c)hEicPNCBJ1&4m(kd9-ep;gQ2Czk$M7z2RlP(m6<M`FYa{Vg!w|ai^CYgs"
    "_LN`tV@j(8-L-{{j}V?jBQFdj&V<b>EoE~03U$%6G$rnKth=$Hn6`t!ak8cXfIO>GN6GOB)_B{D;!0?W5$+5R1Xbe{"
    "wP6dm$wn@UUt8XroJGkmoKh{7a)2>P<_9SCvj5PhG#ha$l`zQu$nZ}jlZn60iy~yI5`&)Ze+Z0wrcRaVzZ5(_rc?9="
    "+)~#qLm|r69d3q_o}3!VSDAS@CM)gX+PosY8q$=GRDl?gqTRnnYW=W934|jShG{BBYR0t~E{uLEF+&rVM3b>62r`jp"
    "lB3oQw|!;OdpJ0y_tVrf1*$zrJ$PJsoFbReDg0VZ^8qv#`em3L-0orS(E=WIQ@)dKbsMMX5KKj<Vyd!M*>43)pM#Yk"
    "U@g<SSja3B)$&pj!Y(B)_mv|1%nuHU5<qTYddt!32F5c_=$!pe(S4BbVya-q%zm#$Fyoo4+!4{Z1Vd7zD*Oq#iF6E#"
    "HUjgN)-0m+MT1u!rar4G)pTVeUWfB(cDssna@y9JuwpR}Q^2&hV5#b(cOEaHEY?)INr`Ggr9|?NAJUq8Q*%2kQ`Xa9"
    "{-P1x*{VW>+ar!h0w+B+ST2~4(r>Z0BC2~;g7Z>G#fX-fbY?irQWW5u{0H4;ohgVO3AWPzjpLk^Ms$7NJi_u0j5~s1"
    "5s7}h+P%4MzcjQ<)dZB$R+V#zw(53#ZVr;bsRw#*eghUDT*I9%2WlqZTeS!x$0~Idol=5Btq;{!`QoXP$#f>P(?h|*"
    "xt>4d<Mg2X^nAX&zJ}b3eXM<qt0ra_hY<3j!Ps1S5E0J4N_D|2I1`&l2|hVLV!7CW1Y|ygT%`0lFPEY)DRqGcJ-r>}"
    "7~-ss_c2JvHHJ}I<Vh>U0b}CFj_M!$9kM5A5Dog^6iOdgSUb7A5=t{4A;TiYX1E+qgjGSZyKI2@idr3#sEQC8LtQJx"
    "-t{=Ossd;LrOA8>!|P3V`%?J@dzdUtl%1mJ2wNt8m~@mu_V)KP2j&EziVR#l#b-9RI<S~b)DM~_^+kJ`$^4(f%CPon"
    "2ZSv}*)Er6UM$DrK#8)}iQr;`xEqIkJGNBGi|R2VU+FI?xB=#@9!Rz-a<}wK1;aSy4jjt+muZXTm`eK<ZvvS%DZ(aX"
    "E~3q3ZV{EID2B#Ws$eEHAafGNJ00&PEKTH|ti9T8rDpQc8TEdM{yO<HX7KQp1TdpYClDZ_RnTL0e51R=b~T-&FsJ$<"
    "&A+(DBz2w6-@p1Umz+&xvd;17QRL+iY}a)?E3<fF>fIHbM$>X}7bh%aGyzGsuQXV_W3;a-XAuWk?arfeJc3PkMONT("
    "GU|`#gZb%pWV|0Pm$tQ@i8oe5bb?Ng?%ZAeveB}gjw;#2-Vz~9rBrpza-dZVM%9k03q3VOjkf%1K2FJ@FuRM%BfbKZ"
    "0<yorDhy@6!b&%$XxR^6)o(R&YpHC|f6NgytX^#1yWMgzZgWBXn0BGpoGhp_0&jw%`Fa}ExxjR5J)RQcuRA?|v&kZe"
    "tS42Ir4K5Hz%}L<QZl0kbdELHN|%_8u_OF|qMu|qqIW<(=a|v4JWJF_wvm<(&N^&eQu(9GX;HALIob%CxY&<wQBIqD"
    "ui^sEaOVqt7<&ft+2X{b+CxP8xezR_K~K|<wcJ(ZFv*ST-GKj6h&zF<jb-E`?k3&_YF1~3s@F<)KISK`pzar#Ch;zj"
    "6q!wewc1}v=Qpx!kearQVD@EZ0wlGQNqXr;Q~sn#w8P3!QFA_X6+erAVBDyvhEKVUD?lc00=Z3gue63>Ea#9Hz0(jA"
    "s4Xd(puY8B8ot8N)np&Bu^u2ysfs>v?7vU=$wfc3!bcRhx}*_k|2Pe<kKve+nBSei{zeUs(WM#DzJ6f*U5vEv7P5tf"
    "D6_MT^<O=%J?DPqMMN{@%Ed3Ry`pS6(God~$CD^j{mVs*L#Gfo$*`24sxcd|&%-4g_8j3R@4}4+D=1fnyCqnf`cwEC"
    "qUP0aAs4|7)tmy&Gn%P9>;jschT?%e<#oBkA@M{?>9Q#RepexWgj~QacC`r!$~BqL_Q^k)lk03gBDCawc~sb;&w@Gb"
    "$9W89R{f7MWFu&K0|&T<+F>~=-gHHfMf!-FnMP(+)DH6_veGp_jJBghIwK*OrdO-3w7dobxj%p74P;immVqHt6$S0@"
    "k*KPW1lw)7wR`>jm`}{6M3@^6Z!0UU3!m3eJq7;+Q8eX}MTHOdPu1v3uo@v~0rxfby)|&BC)|##Gq77E7%U{QK?rCA"
    "CyTij^sV<G8{ID#ZEfOq;E68`>n&LR5&X|9Grd4^e)Vr<)&iS<h#6VVer;qqT&>D>p3xQa{JLX;({u|+0HU}qM4#6C"
    "gMYfCpty3B0;&yVzFKjA-eydA@)1NAyK}@_l}K5KI_y*fWs<Kms~^QVH}c~09*b%*m8}v(BVmPKTtm@zFdK?oXGEh+"
    "3Eod_C5p8Que{_EB=ioh>Y6x1x<OEN;jKSUrBIp!XL-#DZ_^hKXO1vPQdU^%4?(R$lmX~;J=ijec0Q$C>~z+2+_JV@"
    "8Z+m8K?&P;*l##ekTY(d>~e2%yfXKyviLWnVI%*x4S>^zn*tOSj=KeMdM^lsw3m6wB7e1`b|xaE!TDF0Xk5eIW*bLf"
    "aDuM<wB;ZvJ*c;^ELfX!2pIfiwF-dDE~5Etm<r-L3ic|&j7QWq-P_HIdWmYRu6xK4p$d*WDn&(W4yirTOL+>{y9B<4"
    "<M->1S--}i98gNVrq2GA)Um0<0wjsLYpA!{7{qOenR9WgitAYBX@Uz7HPw|jzxu74%e(~f-ZI&*99c%375hXKNA|OC"
    "4DCvM1LRki{HHh>C`EG;Bn<aTqD*O*<LHt8PDQqx^}1!LGViQbw6zXtk`Wa`+IasBRi9r~{t?}U5z3C}1db^s+7Rpb"
    "oA`;sqZ5Hs7!VVw4yC5>mP<tzczrmY#tQQId0e%nHB~!l=K*P<LZkHXWtpX&nF4INQz5$oetu5%AiLge`AU&~r(&y&"
    "1}GeW=WBr}3Cyk%f=nEw*_yg`cZv#@N`A$4T1AwmTSVt|bj+?u8l!sp2D7^9NT>Ewwy>zB=+|9ABcCqfc^BP<AW+at"
    "1@7(}pn}jQXTU%MXjRan(|HDEk^^|=8+qE^!TvG8s!U)0G$5DgHJqGPMJA@dLUFI{QH3@(qeDcfKr|Ox$o~~#ifDs?"
    "!Y4{Bl3`^I-Nj9{m=1R`L>ty?@W`)4@T<>@2ly<};k(_1>k=a1Ph5HCVwI^ut-%%^Bba4!U`D}p4&NLT3Nn&zkzw-7"
    "FtlAIQiDnnbQr(pJ@>UWaeUi%%ImG_R}?y}p)=lUThK_XPN+fH=q}nC=)=Nrzo%fO)U3K>zW;3EwTG(WTj_$v_|r8|"
    "*fUy#v&*_$LckWi;$*o3B}iiI+m@x5>KZNe+$dL=%nU+7fcP<E6;NhBcZq$E5d|3aZ{+9Cqe8fU`5s<1=+}Ukc#z?C"
    "a0aL>4=2TH3aZP6e-2ry=By;@%4y*b^x>AW;;`dHG2)Hhr5@m~o28{Qk3Pcs+MB8xqa2PzN)^V=^*<Q8qhWFW=`F4g"
    "i;CN;h6TK@_Jhc!<xE0rH?@CQ7=NtRebPnUL1=d)L}q-BBF3HPh8{vOt{f?DhK%=}yFOp%?uhCT?iMA{sJeOPtZ`W="
    "=-vGtGw<q$Dv@e?PzCRK@!FY$D<Wu|a^g%)M5VgfOSDNJ-lBq*Uae><G^nZ|t0R5BB>EZ}j|e<kiu~3BKd)c8ZmCf~"
    "fKnH)bu3cUThyO%N@Hkh5JgoTp4`Fy?X>>-`zvFq`g2Ak{VhL}<?PaE7hTC=`^}58es#xU;_;C<jBV&+aT#w3bTr}f"
    "=VC5KKqLY`GqM9R*~H~?)}9FS;@`k-2>KK!KK->oznI$jnvU<c=~a(u3g0i&jMoK(eZu80w?|I*l@_-`yYR`Rc|P8<"
    "fS&5FKC+$;nq8>zYQlHol^FGDsgJ>39YjUu*tS)Oq9?rF@2>GhQ|Ybh6$nRVmoKAsTFo~#;ZEx34H2O<{c81aLy?-8"
    "tE*5odUwLbN!yky%Pz(h6Q`Xk+{;2Pjs?c+tz^cqUJoLeRRrVd+^zjc`BGVpWz~DTGB+LMq{`z}z`&6}%8l<YjTNPM"
    "_q?haG1YT)@S4&2QQgt(Bv;>^iqfvczDC!8ON#OCLN($l?&o!F;vup>8R1o8B7;2LRmh#4Fq-Jg6jbSr9b3}`LcAhY"
    "j*3kxO4q3m)mGTYOWM@u`4i&k=*ZbAI<pmK{9e<0N9{(LPV4gfT0sO-BeiD!wFGh*zwi*?_J%k%H}S2ut46R%0eIE@"
    "rV^_aD!}7k6B%m8zrZmr^4{RM28!N0^`x}&tD3quKXZ-F_Za-#JW%@b8h<<QZ@F|aUqoHz(OK_oIr){YXx~%t61yu>"
    "uDL^_)<<sneU1Wm)JW8@v3a~c_in$SHc3%zJGq7X1ffr7KcYtQ0;^wfa2M){j-8?~rTW2ZE#6OaX7osji3zb}B*1K="
    "s6^f*;br4Rg`=jHG`uXS-nV#kp+ywdaE%UXU4%7rd;J0Tyx>#Dc45J8bUvrgBW*#nKY(awR0`!E6!?CfDkp%|C!>t*"
    "?1>akow|HyG#Xlaa<{OQ#3-5fx?W!thN(A8UEhhN6u-z6UF>Q=ct}N6S9dVD1xqOy0M}%njq!gS(HB@%_E|V8!B=Ow"
    "fOtQ@1^rH*oPRT5j+VBs)<2PxE=6xixT)1mYJNQro78JTjIf@}tFLR7la4P~TH{Bzc7EmerdEwNM9%*-7@}r_#J~Uk"
    "2h3P{MF"
)
