"""Библиографические ссылки, URL и метаданные каталогов (main_sources.txt)."""
from __future__ import annotations

DATA_SOURCES = {
    'HELIO4CAST_SIRCAT': {
        'url': 'https://helioforecast.space/sircat',
        'description': 'Каталог Stream Interaction Regions (SIR/CIR). Ключевые метки: SIR start и HSS start (Stream Interface).',
        'spacecraft': 'Wind (L1)',
        'review_doi': '10.1007/lrsp-2011-6'  # Richardson 2018
    },
    'JIAN_SIR_LIST': {
        'url': 'https://izw1.caltech.edu/ACE/ASC/DATA/level3/SIR_List_1995_2009_Jian.pdf',
        'description': 'Каталог Lan Jian (1995–2009) для верификации Stream Interface (SI).'
    },
    'IPSHOCKS': {
        'url': 'https://ipshocks.helsinki.fi/',
        'description': 'База данных межпланетных ударных волн (IPShocks, Хельсинки). Разметка Fast Forward (FF) vs Fast Reverse (FR).'
    },
    'HARVARD_SHOCKS': {
        'url': 'https://lweb.cfa.harvard.edu/shocks/ac_master_data/',
        'description': 'База данных ударных волн Гарвардского центра астрофизики.'
    },
    'DONKI': {
        'url': 'https://kauai.ccmc.gsfc.nasa.gov/DONKI/search/',
        'description': 'Каталог космической погоды CCMC NASA (Interplanetary Shocks).'
    },
    'RICHARDSON_CANE_ICME': {
        'url': 'https://izw1.caltech.edu/ACE/ASC/DATA/level3/icmetable2.htm',
        'description': 'Каталог ICME (Richardson & Cane). Содержит флаг магнитного облака mc_flag и время ударной волны disturbance_time.',
        'review_doi': '10.1007/lrsp-2015-4'  # Kilpua et al. 2017
    },
    'WIND_ICME_CATALOG': {
        'url': 'https://wind.nasa.gov/ICME_catalog/ICME_catalog_viewer.php',
        'description': 'Официальный каталог ICME КА Wind (Nieves-Chinchilla et al.). Тонкая классификация магнитных жгутов (Fr, Cx, Er).'
    }
}

SCIENTIFIC_PAPERS = {
    'KILPUA_2017': {
        'doi': '10.1007/lrsp-2015-4',
        'title': 'Coronal Mass Ejections and Their Interplanetary Manifestations',
        'journal': 'Living Reviews in Solar Physics'
    },
    'RICHARDSON_2018': {
        'doi': '10.1007/lrsp-2011-6',
        'title': 'Solar wind stream interaction regions throughout the heliosphere',
        'journal': 'Living Reviews in Solar Physics'
    },
    'NGUYEN_2023': {
        'doi': '10.3389/fspas.2023.1240323',
        'title': 'Automatic identification of interplanetary coronal mass ejections using machine learning',
        'journal': 'Frontiers in Astronomy and Space Sciences'
    },
    'ROBERTS_2022': {
        'doi': '10.1029/2022SW003149',
        'title': 'Deep Learning for Automatic Detection of ICMEs',
        'journal': 'Space Weather (AGU)'
    },
    'SWSC_2025': {
        'doi': '10.1051/swsc/2025016',
        'title': 'Machine learning for solar wind operational forecasting',
        'journal': 'Journal of Space Weather and Space Climate'
    }
}

