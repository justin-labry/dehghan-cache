# Author: Seungjae Shin <sjshin0505@{etri.re.kr, gmail.com}>

import logging
import datetime

from influxdb import InfluxDBClient


logger = logging.getLogger(__name__)


class InfluxDBCollector:
    def __init__(self):
        self._config = None
        self._interval = None
        self._virtual_simu_start_time = None
        self._client = None
        self._data = []

    def connect(self, config: dict):
        host = config['host']
        port = config['port']
        username = config['username']
        password = config['password']
        database = config['database']
        self._interval = config['perf_measure_interval']
        self._virtual_simu_start_time = datetime.datetime.strptime(config['virtual_simu_start_time'],
                                                                   '%Y/%m/%d-%H:%M:%S')
        self._client = InfluxDBClient(host=host, port=port, username=username, password=password)
        self._client.switch_database(database)

    def close(self):
        pass
        self._client.close()
        self._client = None

    def add_step_point(self, info: dict, additional_info: dict):
        virtual_time = (self._virtual_simu_start_time +
                        datetime.timedelta(seconds=self._interval * info['episode_step_cnt']))
        self._data.append(
            {
                'measurement': 'episode_step_measurement' + '_' + additional_info['algorithm'],
                'tags': {
                    'episode_step_cnt': info['episode_step_cnt'],
                },
                'time': virtual_time.strftime('%Y-%m-%d %H:%M:%S'),
                'fields': {
                    'episode_id': info['episode_id'],
                    'obj_value': info['obj_value'],
                    'util_value': info['util_value'],
                    'cache_cost_value': info['cache_cost_value'],
                    'cache_size': info['cache_size'],
                    'cache_used': info['cache_used'],
                    'avg_hit_prob': info['avg_hit_prob']
                }
            })

        logger.debug("addtional_info['hit_prob_estimation']={}".format(additional_info['hit_prob_estimation']))

        for i in range(len(additional_info['hit_prob_estimation'])):
            self._data.append(
                {
                    'measurement': 'episode_step_hit_prob_measurement' + '_' + additional_info['algorithm'],
                    'tags': {
                        'episode_step_cnt': info['episode_step_cnt'],
                        'content_id': i+1  # content ID = list index + 1
                    },
                    'time': virtual_time.strftime('%Y-%m-%d %H:%M:%S'),
                    'fields': {
                        'cid': i + 1,
                        'episode_id': info['episode_id'],
                        'hit_prob': additional_info['hit_prob_estimation'][i]
                    }
                })

    def add_oi_step_point(self, info: dict):
        virtual_time = self._virtual_simu_start_time + \
                       datetime.timedelta(seconds=self._interval * info['episode_oi_step_cnt'])
        self._data.append(
            {
                'measurement': 'episode_step_measurement' + '_' + info['algorithm'],
                'tags': {
                    'episode_oi_step_cnt': info['episode_oi_step_cnt'],
                },
                'time': virtual_time.strftime('%Y-%m-%d %H:%M:%S'),
                'fields': {
                    'oi_agg_req_rate': info['oi_agg_req_rate'],
                    'oi_obj_value': info['oi_obj_value'],
                    'norm_oi_obj_value': info['norm_oi_obj_value'],
                    'oi_cache_size': info['oi_cache_size'],
                    'ep_obj_value': info['ep_obj_value'],
                    'norm_ep_obj_value': info['norm_ep_obj_value'],
                    'ep_lta_oi_obj_value': info['ep_lta_oi_obj_value'],
                    'norm_ep_lta_oi_obj_value': info['norm_ep_lta_oi_obj_value']
                }
            })

    def write_points(self):
        if len(self._data) > 0:
            self._client.write_points(self._data)
        self._data = []

    def is_open(self):
        return True if self._client else False

    def _write_points(self, data):
        self._client.write_points(data)
